extends Control
## RGB and placement metadata are committed together on the main thread.

const MAX_HEADER := 262144
const MAX_PACKET := MAX_HEADER + 8 + 1280 * 720 * 3
const FRAME_TIMEOUT_MS := 2200
const KEYS := {
	KEY_H: "home", KEY_SPACE: "stop", KEY_R: "reset", KEY_F: "auto",
	KEY_1: "limit", KEY_T: "route", KEY_V: "verify",
}
const DIRECTIONS := {
	KEY_W: Vector2.UP, KEY_UP: Vector2.UP, KEY_S: Vector2.DOWN, KEY_DOWN: Vector2.DOWN,
	KEY_A: Vector2.LEFT, KEY_LEFT: Vector2.LEFT, KEY_D: Vector2.RIGHT, KEY_RIGHT: Vector2.RIGHT,
}

@onready var _rgb: TextureRect = $RGB
@onready var _avatar: TextureRect = $Avatar
@onready var _pet = $Pet
@onready var _hud = $Overlay

var _port := 47707
var _socket := StreamPeerTCP.new()
var _buffer := StreamPeerBuffer.new()
var _packet_length := 8
var _texture: ImageTexture
var _frame: Dictionary = {}
var _connected := false
var _retry_at := 0
var _last_packet := 0
var _held := {}
var _drawing := false
var _vertices: Array = []
var _clean := false
var _ball := false
var _capture_path := ""
var _capture_id := 0
var _pass_samples := {7:"start", 35:"preview", 87:"high", 117:"low", 151:"side", 178:"return"}
var _exiting := false


func _ready() -> void:
	get_tree().auto_accept_quit = false
	_buffer.resize(MAX_PACKET)
	_avatar.texture = _pet.get_texture()
	var args := OS.get_cmdline_user_args()
	for i in range(args.size() - 1):
		match args[i]:
			"--port":
				_port = args[i+1].to_int()
			"--capture-path":
				_capture_path = args[i+1]
			"--capture-id":
				_capture_id = args[i+1].to_int()
	if _port < 1 or _port > 65535:
		push_error("Invalid local TCP port")
		get_tree().quit(2)
		return
	if not _capture_path.is_empty() and (not _capture_path.is_absolute_path() or _capture_path.get_extension().to_lower() != "png"):
		push_error("Capture requires an absolute PNG path")
		get_tree().quit(2)
		return
	_hide_frame("正在连接本地服务")


func _process(_delta: float) -> void:
	if _exiting:
		_socket.poll()
		if _socket.get_status() == StreamPeerTCP.STATUS_CONNECTED:
			_receive()
		else:
			get_tree().quit()
		return
	var now := Time.get_ticks_msec()
	if _socket.get_status() == StreamPeerTCP.STATUS_NONE and not _connected:
		if now < _retry_at:
			return
		if _socket.connect_to_host("127.0.0.1", _port) != OK:
			_disconnect("未连接本地服务，正在重试")
		return
	_socket.poll()
	match _socket.get_status():
		StreamPeerTCP.STATUS_CONNECTING:
			return
		StreamPeerTCP.STATUS_CONNECTED:
			if not _connected:
				_socket.set_no_delay(true)
				_connected = true
				_last_packet = now
				_hide_frame("已连接，等待第一帧画面")
		_:
			_disconnect("连接已断开，正在重试")
			return
	# The server keeps the last acknowledged frame for polygon coordinates.
	if _drawing:
		return
	_receive()
	if _connected and now - _last_packet > FRAME_TIMEOUT_MS:
		_hide_frame("画面输入超时，等待新画面")


func _receive() -> void:
	# A camera image spans many TCP receive windows. Drain them in the same
	# render tick, but never wait for a complete packet or starve input.
	var deadline := Time.get_ticks_usec() + 3000
	while _buffer.get_position() < _packet_length:
		if Time.get_ticks_usec() >= deadline:
			return
		var remaining := _packet_length - _buffer.get_position()
		var available := mini(_socket.get_available_bytes(), remaining)
		if available <= 0:
			if _buffer.get_position() == 0:
				return
			continue
		var read := _socket.get_partial_data(available)
		if read[0] != OK or _buffer.put_data(read[1]) != OK:
			_disconnect("画面接收中断，正在重试")
			return
		if _packet_length == 8 and _buffer.get_position() == 8:
			var header_size := _buffer.data_array.decode_u32(0)
			var rgb_size := _buffer.data_array.decode_u32(4)
			if header_size < 2 or header_size > MAX_HEADER or rgb_size not in [640*360*3, 1280*720*3]:
				_disconnect("画面包长度异常，正在重试")
				return
			_packet_length = 8 + header_size + rgb_size
	var packet := _buffer.data_array
	var start := 8 + packet.decode_u32(0)
	var length := packet.decode_u32(4)
	_buffer.seek(0)
	_packet_length = 8
	var meta: Variant = JSON.parse_string(packet.slice(8, start).get_string_from_utf8())
	if not meta is Dictionary or not meta.has_all(["id", "width", "height", "placed", "visible"]):
		_disconnect("帧信息无效，正在重试")
		return
	var w := int(meta.width)
	var h := int(meta.height)
	if w not in [640, 1280] or h != w * 9 / 16 or w * h * 3 != length:
		_disconnect("画面尺寸不匹配，正在重试")
		return
	if meta.placed and meta.visible and not meta.has_all(["x", "y", "size"]):
		_disconnect("缺少定位信息，正在重试")
		return
	var image := Image.create_from_data(w, h, false, Image.FORMAT_RGB8, packet.slice(start, start+length))
	if _texture == null or _texture.get_size() != Vector2(image.get_size()):
		_texture = ImageTexture.create_from_image(image)
		_rgb.texture = _texture
	else:
		_texture.update(image)
	_last_packet = Time.get_ticks_msec()
	_frame = meta
	_rgb.visible = true
	_refresh()
	if not _capture_path.is_empty() and _frame.get("mode") in ["demo","replay"] and (_avatar.visible or _view() != "rgb"):
		if _frame.has("perspective") and not _frame.has("world") and _frame.mode == "demo":
			for fid in _pass_samples.keys():
				if int(_frame.id) >= fid:
					_capture_once(_capture_path.get_base_dir().path_join(_pass_samples[fid]+".png"))
					_pass_samples.erase(fid)
					break
		elif int(_frame.id) >= _capture_id:
			_capture_once(_capture_path)
			_capture_path = ""
	_send({"type": "ack", "id": int(_frame.id), "fps": Engine.get_frames_per_second()})


func _capture_once(path: String) -> void:
	await RenderingServer.frame_post_draw
	var image := get_viewport().get_texture().get_image()
	if image == null or image.is_empty() or image.save_png(path) != OK:
		push_error("Failed to save the composited viewport to " + path)
	else:
		print("Familiar viewport saved to ", path)


func _view() -> String:
	return str(_frame.get("spatial", {}).get("view", "rgb"))


func _refresh() -> void:
	if _frame.get("placed", false):
		_pet.set_motion(float(_frame.get("heading", 0.0)), float(_frame.get("speed", 0.0)),
				str(_frame.get("state", "idle")), _frame.get("pose3d", {}))
	var body_view := _view() in ["rgb", "walk"]
	_avatar.visible = body_view and _frame.get("placed", false) and _frame.get("visible", false) and not (_ball or _clean or _drawing)
	if _avatar.visible and _pet.perspective:
		_avatar.position = Vector2.ZERO
		_avatar.size = size
	elif _avatar.visible:
		var side := 2.0 * float(_frame["size"]) / float(_pet.LENGTH_UV)
		_avatar.size = Vector2(side, side)
		_avatar.position = _hud.screen(_frame.x, _frame.y) - _pet.ANCHOR_UV * side
	_hud.present(_frame, _ball, _clean, _drawing, _vertices, _texture)


func _hide_frame(message: String) -> void:
	if _held.size() > 0:
		_release_keys()
	_clean = false
	_frame = {}
	_rgb.visible = false
	_avatar.visible = false
	_hud.waiting(message)


func _disconnect(message: String) -> void:
	_connected = false
	_socket.disconnect_from_host()
	_socket = StreamPeerTCP.new()
	_buffer.seek(0)
	_packet_length = 8
	_drawing = false
	_vertices = []
	_clean = false
	_retry_at = Time.get_ticks_msec() + 800
	_hide_frame(message)


func _send(payload: Dictionary) -> void:
	if _connected and _socket.put_data((JSON.stringify(payload) + "\n").to_utf8_buffer()) != OK:
		_disconnect("控制连接中断，正在重试")


func _key(action: String) -> void:
	_send({"type": "key", "key": action})


func _move() -> void:
	var v := Vector2.ZERO
	for code in _held:
		v += DIRECTIONS[code]
	v = v.normalized()
	_send({"type": "move", "dx": v.x, "dy": -v.y})


func _release_keys() -> void:
	if not _held.is_empty():
		_held.clear()
		_move()


func _toggle_polygon() -> void:
	if not _frame.get("placed", false) or _frame.get("mode") == "replay" or _view() != "rgb":
		return
	if _drawing:
		_drawing = false
	elif not _frame.get("polygon", []).is_empty():
		_send({"type": "polygon", "id": int(_frame.id), "points": []})
	else:
		_release_keys()
		_key("stop")
		_drawing = true
	_vertices = []
	_refresh()


func _click(event: InputEventMouseButton) -> void:
	# Geometry previews may be older than the current camera frame or in another projection.
	if not event.pressed or _frame.is_empty() or _view() != "rgb" or not Rect2(Vector2.ZERO, size).has_point(event.position):
		return
	# Undo the pixel-center mapping from tracker coordinates to the design canvas.
	var p := (event.position * 0.5 - Vector2(0.5, 0.5)).clamp(Vector2.ZERO, Vector2(639, 359))
	if _drawing:
		if event.button_index == MOUSE_BUTTON_LEFT and _vertices.size() < 96:
			_vertices.append([p.x, p.y])
			_refresh()
		return
	if event.button_index in [MOUSE_BUTTON_LEFT, MOUSE_BUTTON_RIGHT]:
		var kind := "check" if _clean or event.button_index == MOUSE_BUTTON_RIGHT else "place"
		_send({"type": kind, "id": int(_frame.id), "x": p.x, "y": p.y, "clean": _clean})


func _input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		_click(event)
		return
	if not event is InputEventKey or event.echo:
		return
	var code: Key = event.keycode
	if code in [KEY_ESCAPE, KEY_Q] and event.pressed:
		_quit()
		return
	if code == KEY_F11 and event.pressed:
		var win := get_window()
		win.mode = Window.MODE_WINDOWED if win.mode == Window.MODE_FULLSCREEN else Window.MODE_FULLSCREEN
		return
	if code == KEY_TAB and event.pressed:
		_hud.toggle_debug()
		return
	if _frame.is_empty():
		return
	if code == KEY_P and event.pressed and not _clean:
		_toggle_polygon()
		return
	if _drawing:
		if code in [KEY_ENTER, KEY_KP_ENTER] and event.pressed and _vertices.size() >= 3:
			_send({"type": "polygon", "id": int(_frame.id), "points": _vertices})
			_drawing = false
			_vertices = []
			_refresh()
		elif code == KEY_BACKSPACE and event.pressed and not _vertices.is_empty():
			_vertices.pop_back()
			_refresh()
		return
	if code in [KEY_Z, KEY_X] and event.pressed and not _clean and _frame.has("world") and _frame.placed:
		_key("turn_left" if code == KEY_Z else "turn_right")
	elif code == KEY_C and event.pressed and not _clean and _frame.has("perspective"):
		_key("projection")
	elif code in [KEY_G, KEY_O] and event.pressed and not _clean and _frame.has("spatial") and _frame.placed:
		_key("view" if code == KEY_G else "occlude")
	elif code == KEY_V:
		_clean = event.pressed
		if _clean:
			_release_keys()
			_key("verify")
		_refresh()
	elif code in DIRECTIONS:
		if event.pressed and not _clean:
			_held[code] = true
		else:
			_held.erase(code)
		_move()
	elif code == KEY_B and event.pressed:
		_ball = not _ball
		_refresh()
	elif code in KEYS and event.pressed and not _clean:
		_release_keys()
		_key(KEYS[code])


func _quit() -> void:
	if not _exiting:
		_exiting = true
		_key("quit")
		# Drain the last in-flight image instead of losing its submission ACK.
		await get_tree().create_timer(0.20).timeout
		get_tree().quit()


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		_quit()
	elif what == NOTIFICATION_APPLICATION_FOCUS_OUT and is_node_ready():
		_release_keys()
		_clean = false
		_refresh()
