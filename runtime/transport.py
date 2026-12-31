"""One outstanding packed RGB + pose message on a local TCP connection."""
import json
import queue
import socket
import struct
import threading
from time import perf_counter


def encode(meta,rgb):
    if rgb.shape!=(meta['height'],meta['width'],3) or rgb.dtype.name!='uint8':
        raise ValueError('Invalid camera plane')
    header = json.dumps(meta,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
    return struct.pack('<II',len(header),rgb.nbytes)+header


class Link:
    def __init__(self,port):
        self.server = socket.socket()
        self.server.bind(('127.0.0.1',port))
        self.port = self.server.getsockname()[1]
        self.server.listen(1)
        self.conn = None
        self.events = queue.Queue(maxsize=256)
        self.pending = None
        self.acks = 0
        self.mismatches = 0
        self.closed = threading.Event()
        self.outbox = queue.Queue(maxsize=1)
        self.free = threading.Event()
        self.free.set()

    def connect(self,timeout=30.):
        self.server.settimeout(timeout)
        self.conn,_ = self.server.accept()
        self.conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.server.close()
        for callback in (self.receive,self.send):
            threading.Thread(target=callback,daemon=True).start()

    def receive(self):
        try:
            with self.conn.makefile('rb') as source:
                while not self.closed.is_set():
                    line = source.readline(16385)
                    if not line or len(line)>16384:
                        break
                    e = json.loads(line)
                    if not isinstance(e,dict):
                        break
                    e['received'] = perf_counter()
                    if e.get('type')=='ack':
                        if self.pending is None or e.get('id')!=self.pending:
                            self.mismatches += 1
                            continue
                        self.acks += 1
                        self.pending = None
                        self.free.set()
                    self.events.put_nowait(e)
        except (OSError,ValueError,queue.Full):
            pass
        finally:
            self.closed.set()

    def drain(self):
        while True:
            try:
                yield self.events.get_nowait()
            except queue.Empty:
                break

    def present(self,meta,rgb):
        if self.closed.is_set() or not self.free.is_set():
            return False
        self.free.clear()
        self.pending = meta['id']
        self.outbox.put_nowait((encode(meta,rgb),rgb))
        return True

    def send(self):
        try:
            while not self.closed.is_set():
                packet = self.outbox.get()
                if packet is None:
                    return
                header,rgb = packet
                self.conn.sendall(header)
                self.conn.sendall(memoryview(rgb).cast('B'))
        except OSError:
            self.closed.set()

    def close(self):
        self.closed.set()
        try:
            self.outbox.put_nowait(None)
        except queue.Full:
            pass
        if self.conn is not None:
            try:
                self.conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.conn.close()
        self.server.close()
