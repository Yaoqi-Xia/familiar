extends Control
## The display layer never contributes pixels or state to the tracker.

const PAPER := Color("#f5f8fc")
const MUTED := Color("#bfd0dd")
const MINT := Color("#8bedcb")
const SUN := Color("#ffce84")
const ROSE := Color("#ff9a9a")
const INK := Color("#101c29")
const STATUS := {"ready": "等待放置", "good": "定位稳定", "fair": "定位一般", "poor": "定位较弱", "lost": "定位丢失"}
const MODE := {"live": "相机", "replay": "回放", "demo": "演示"}
const BEHAVIOR := {"idle": "待机", "look": "张望", "walk": "行走", "rest": "休息", "alert": "警觉"}
const PLAN := {"idle": "待机", "auto": "漫步", "home": "回家", "route": "往返", "manual": "手动"}
const CAMERA := {"3d": "三维透视", "classic": "固定视角", "waiting": "等待视角", "lost": "视角丢失"}
const VIEW := {"rgb": "实景", "depth": "深度", "normal": "法线", "height": "相对高度", "walk": "通行范围", "cloud": "点云"}
const WALK_KEY := {"可行走": Color("#62dfa5"), "缓冲区": Color("#ffbe59"), "障碍物": Color("#fa706b"), "未知": Color("#afb7c2")}

var _font := SystemFont.new()
var _strong := SystemFont.new()
var _panel := StyleBoxFlat.new()
var _data := {}
var _notice := ""
var _ball := false
var _debug := false
var _clean := false
var _drawing := false
var _vertices: Array = []
var _guide_until := 0
var _foot := Vector2.ZERO
var _drawing_avatar := false
var _spatial := {}
var _view := "rgb"
var _background: Texture2D


func _ready() -> void:
	_font.font_names = PackedStringArray(["Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Micro Hei"])
	_strong.font_names = _font.font_names
	_strong.font_weight = 700
	_panel.bg_color = Color(0.04, 0.09, 0.14, 0.80)
	_panel.border_color = Color(0.92, 0.98, 1.0, 0.17)
	_panel.set_border_width_all(1)
	_panel.set_corner_radius_all(16)
	_panel.shadow_color = Color(0.0, 0.0, 0.0, 0.12)
	_panel.shadow_size = 5
	_panel.shadow_offset = Vector2(0, 2)
	set_process(false)


static func screen(x: float, y: float) -> Vector2:
	return Vector2(x, y) * 2.0 + Vector2.ONE


func waiting(message: String) -> void:
	if _data.is_empty() and _notice == message:
		return
	_data = {}
	_spatial = {}
	_background = null
	_view = "rgb"
	_notice = message
	_drawing = false
	_clean = false
	set_process(false)
	queue_redraw()


func present(data: Dictionary, ball: bool, clean: bool, drawing: bool, vertices: Array, background: Texture2D) -> void:
	if data.get("placed", false) and not _data.get("placed", false):
		_guide_until = Time.get_ticks_msec() + 5200
	_data = data
	_ball = ball
	_clean = clean
	_drawing = drawing
	_vertices = vertices
	_spatial = data.get("spatial", {})
	_view = str(_spatial.get("view", "rgb"))
	_drawing_avatar = _view in ["rgb", "walk"] and data.get("placed", false) and data.get("visible", false)
	_background = background if _drawing_avatar and _view == "rgb" and _spatial.get("occlusion", false) else null
	if _drawing_avatar:
		_foot = screen(data.x, data.y)
	_notice = str(data.get("message", ""))
	set_process(drawing)
	queue_redraw()


func toggle_debug() -> void:
	_debug = not _debug
	queue_redraw()


func _process(_delta: float) -> void:
	# Preview the next segment even though the camera is frozen.
	queue_redraw()


func _width(text: String, px: int, bold := false) -> float:
	var face := _strong if bold else _font
	return ceilf(face.get_string_size(text, HORIZONTAL_ALIGNMENT_LEFT, -1, px).x)


func _text(at: Vector2, text: String, px: int, color := PAPER, bold := false) -> void:
	var face := _strong if bold else _font
	var baseline := at + Vector2(0, (face.get_ascent(px) - face.get_descent(px)) / 2)
	draw_string(face, baseline.round(), text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, color)


func _paw(at: Vector2, s: float) -> void:
	draw_circle(at + Vector2(0, 3)*s, 5.7*s, MINT, true, -1, true)
	for x in [-6.6, 0.0, 6.6]:
		draw_circle(at + Vector2(x, -6.0 if x == 0.0 else -3.6)*s, 2.45*s, MINT, true, -1, true)


func _waiting_screen() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), Color("#0e1824"))
	var center := size * 0.5
	_paw(center + Vector2(0, -56), 2.9)
	_text(center + Vector2(-_width("Familiar", 32, true)/2, 8), "Familiar", 32, PAPER, true)
	_text(center + Vector2(-_width(_notice, 18)/2, 57), _notice, 18, MUTED)


func _status() -> void:
	var quality := str(_data.get("quality", "ready"))
	var color := MINT
	if quality in ["fair", "poor"]:
		color = SUN
	elif quality == "lost":
		color = ROSE
	var text := str(MODE.get(_data.get("mode", "live"), "相机"))
	var world: Dictionary = _data.get("world", {})
	if world.get("model", "") == "Q-C":
		text += "  ·  Q-C"
		if _data.placed and not world.get("show_scores", false):
			text += " 等待同步"
	text += "  ·  " + str(STATUS.get(quality, "等待定位"))
	if _data.placed and _data.get("mode") != "replay":
		text += "  ·  " + str(PLAN.get(_data.get("plan"), "漫步" if _data.get("auto", false) else "手动"))
	var w := 151.0 + _width(text, 15)
	var camera: Dictionary = _data.get("perspective", {})
	var projection := ""
	var divider := w
	if not camera.is_empty():
		var mode := str(camera.get("mode", "waiting"))
		projection = "C  " + str(CAMERA.get(mode, "等待视角"))
		if mode == "3d":
			projection += "   %.0f°   %.2f×" % [camera.pitch, camera.zoom]
		w += 32. + _width(projection, 15, true)
	var x := 20.0
	if _drawing_avatar and _foot.y < 180.0 and _foot.x < w + 78:
		x = size.x - w - 20.0
	draw_style_box(_panel, Rect2(x, 18, w, 43))
	_paw(Vector2(x+23, 39), 0.95)
	_text(Vector2(x+42, 39), "Familiar", 17, PAPER, true)
	draw_circle(Vector2(x+119, 39), 4.2, color, true, -1, true)
	_text(Vector2(x+133, 39), text, 15, MUTED)
	if not projection.is_empty():
		draw_line(Vector2(x+divider, 29), Vector2(x+divider, 49), Color(1, 1, 1, 0.22))
		_text(Vector2(x+divider+15., 39), projection, 15, MINT if camera.mode == "3d" else SUN, true)
	if not _spatial.is_empty() and _data.placed:
		_geometry_status(x > 20.0)


func _geometry_status(left: bool) -> void:
	var label := "G  " + str(VIEW.get(_view, "实景"))
	var ready := bool(_spatial.get("ready", false))
	var status := str(_spatial.get("status", "")).strip_edges()
	if status.is_empty():
		status = "地图就绪" if ready else "等待地图"
	if status.length() > 16:
		status = status.left(15) + "…"
	var stats := "  %.1f Hz" % maxf(0., float(_spatial.get("fps", 0.)))
	var occ := "O  遮挡" + ("开" if _spatial.get("occlusion", false) else "关")
	var first := _width(label, 15, true)
	var middle := _width(status + stats, 15)
	var w := first + middle + _width(occ, 15) + 88.
	var x := 20.0 if left else size.x - w - 20.0
	var y := 39.0
	if _drawing_avatar and _foot.y < 180.0 and x-70.0 < _foot.x and _foot.x < x+w+70.0:
		y = 563.0
	draw_style_box(_panel, Rect2(x, y-21., w, 43))
	_text(Vector2(x+17., y), label, 15, MINT, true)
	draw_circle(Vector2(x+first+38., y), 4., MINT if ready else SUN, true, -1, true)
	_text(Vector2(x+first+50., y), status + stats, 15, PAPER if ready else SUN)
	_text(Vector2(x+first+middle+71., y), occ, 15, MUTED)


func _walk_legend() -> void:
	var w := 22.0
	for label: String in WALK_KEY:
		w += 34. + _width(label, 15)
	var x := (size.x-w)*0.5
	var y := 620.0
	if _drawing_avatar and _foot.y > 555.0 and absf(_foot.x-size.x*0.5) < w*0.5+75.0:
		y = 157.0
	draw_style_box(_panel, Rect2(x, y-19., w, 38.))
	x += 22.0
	for label: String in WALK_KEY:
		draw_circle(Vector2(x, y), 5., WALK_KEY[label], true, -1, true)
		_text(Vector2(x+12., y), label, 15)
		x += 34. + _width(label, 15)


static func occluder_rect(box: Array) -> Rect2:
	# Half-open pixel edges. Clip to the frame before sampling the original camera.
	if box.size() != 4:
		return Rect2()
	var p := Vector2(box[0], box[1])
	var end := Vector2(box[2], box[3])
	if not p.is_finite() or not end.is_finite() or end.x <= p.x or end.y <= p.y:
		return Rect2()
	return Rect2(p, end-p).intersection(Rect2(0, 0, 640, 360))


func _occlude() -> void:
	var scale_uv := _background.get_size() / Vector2(640, 360)
	for box in _data.get("occluders", []):
		if box is Array:
			var region := occluder_rect(box)
			if region.has_area():
				var src := Rect2(region.position*scale_uv, region.size*scale_uv)
				draw_texture_rect_region(_background, Rect2(region.position*2., region.size*2.), src)


func _hint(text: String, color := PAPER) -> void:
	var w := _width(text, 17) + 44.0
	var y := 669.0
	if _drawing_avatar and _foot.y > 615 and absf(_foot.x-size.x/2) < w/2+42:
		y = 100.0
	draw_style_box(_panel, Rect2((size.x-w)/2, y-23, w, 46))
	_text(Vector2((size.x-w)/2+22, y), text, 17, color)


func _path(coords: Array, color: Color, drawing: bool) -> void:
	var pts := PackedVector2Array()
	for p in coords:
		pts.append(screen(p[0], p[1]))
	if pts.is_empty():
		return
	if pts.size() > 1:
		draw_polyline(pts, color, 2.1, true)
	if pts.size() >= 3:
		draw_line(pts[-1], pts[0], color, 1.8, true)
	if drawing:
		for v in pts:
			draw_circle(v, 5.5, INK, true, -1, true)
			draw_circle(v, 3.5, MINT, true, -1, true)
		draw_dashed_line(pts[-1], get_local_mouse_position(), MINT, 1.6, 7.0)


func _sphere() -> void:
	var r := float(_data["size"])
	if not is_finite(r) or r <= 0.0:
		return
	var pos := _foot - Vector2(0, r)
	draw_set_transform(_foot, 0, Vector2(1, 0.21))
	draw_circle(Vector2.ZERO, r*0.86, Color(0.02, 0.08, 0.12, 0.3), true, -1, true)
	draw_set_transform(Vector2.ZERO)
	for i in range(24):
		var t := float(i)/24
		var c := Color("#21626b").lerp(Color("#a1ffe4"), sqrt(t))
		draw_circle(pos + r*t*Vector2(-0.33, -0.41), r*(1-t), c, true, -1, true)
	draw_circle(pos + r*Vector2(-0.34, -0.45), r*0.12, PAPER, true, -1, true)


func _contacts() -> void:
	var home: Variant = _data.get("home", [])
	if home is Array and home.size() == 2:
		var b := screen(home[0], home[1])
		draw_arc(b, 10, 0, TAU, 32, INK, 5.0, true)
		draw_arc(b, 10, 0, TAU, 32, SUN, 2.6, true)
	if _drawing_avatar:
		for v in [Vector2(9, 0), Vector2(0, 9)]:
			draw_line(_foot-v, _foot+v, INK, 4.0, true)
			draw_line(_foot-v, _foot+v, PAPER, 2.0, true)


func _risk_tint(score: float) -> Color:
	return MINT.lerp(SUN, score*2.) if score < 0.5 else SUN.lerp(ROSE, score*2.-1.)


func _forecast(world: Dictionary) -> void:
	# Only the arrow directions are metric. Their lengths are sized for legibility.
	var arrows: Array = world.arrows
	var peak: Array = world.peak
	var radius := clampf(float(_data.size)*1.8, 42., 96.)
	for i in range(4):
		if i == 0 and _data.has("target_xy"):
			continue
		var direction := (screen(arrows[i][0], arrows[i][1]) - _foot).normalized()
		# Leave the head and tail clear even when the fox faces the camera.
		var rise := pow(maxf(0., -direction.y), 3.) * clampf(float(_data.size)*2.6, 40., 125.)
		var v := _foot + direction*(radius+rise)
		var wing := 9. if i == 0 else 6.
		var tail := v - direction*wing
		var side := direction.orthogonal()*wing
		var shape := PackedVector2Array([tail+side, v, tail-side])
		var color := _risk_tint(maxf(peak[i][0], peak[i][1]))
		draw_polyline(shape, INK, 7., true)
		draw_polyline(shape, color, 3.8 if i == 0 else 2.6, true)
		if i == 0:
			draw_line(tail-direction*7., v, INK, 6., true)
			draw_line(tail-direction*7., v, color, 3.4, true)
	var x := size.x-294. if _foot.x < 355. and _foot.y > 330. else 20.
	var y := size.y-237.
	draw_style_box(_panel, Rect2(x, y, 274., 127.))
	x += 17.
	_text(Vector2(x, y+22.), "风险分", 16, MINT, true)
	_text(Vector2(x+66., y+22.), "前进 1 身长 · 四步峰值", 15, PAPER)
	for i in range(2):
		var score := clampf(float(peak[0][i]), 0., 1.)
		var line_y := y+51.+25.*i
		var color := _risk_tint(score)
		_text(Vector2(x, line_y), "碰撞" if i == 0 else "桌边", 15, MUTED)
		draw_rect(Rect2(x+48., line_y-3., 129., 6.), Color(1, 1, 1, 0.16))
		draw_rect(Rect2(x+48., line_y-3., 129.*score, 6.), color)
		var value := "%.0f" % (100.*score)
		_text(Vector2(x+239.-_width(value, 15, true), line_y), value, 15, color, true)
	var angle := roundi(rad_to_deg(world.yaw))
	var label := "初始朝向" if angle == 0 else ("向左 " if angle > 0 else "向右 ") + str(absi(angle)) + "°"
	_text(Vector2(x, y+104.), "身体    " + label, 15, PAPER)
	_text(Vector2(x+152., y+104.), "每步 0.25 L", 15, MUTED)


func _diagnostics() -> void:
	if _view == "rgb":
		_path(_data.get("ring", []), Color(1.0, 0.8, 0.46, 0.75), false)
		_path(_data.get("polygon", []), MINT, false)
		for p in _data.get("points", []):
			var at := screen(p[0], p[1])
			draw_circle(at, 3.8, INK, true, -1, true)
			draw_circle(at, 2.5, MINT, true, -1, true)
		_contacts()
	var x := 930.0 if _drawing_avatar and _foot.x < size.x/2 else 20.0
	draw_style_box(_panel, Rect2(x, 79, 330, 375 if _spatial.is_empty() else 445))
	x += 18
	_text(Vector2(x, 106), "空间定位", 18, MINT, true)
	_text(Vector2(x+180, 106), "第 %d 帧" % int(_data.id), 15, MUTED)
	var limit := float(_data.get("limit", 0))
	var reach := "不限" if limit == 0 else "%d L" % int(limit)
	var lines := [
		"状态     %s     ·     速度 %.2f L/s" % [BEHAVIOR.get(_data.get("state", "idle"), "待机"), _data.get("speed", 0.0)],
		"净距     %.2f L     ·     设定半径 %s" % [_data.get("distance", 0.0), reach],
		"参考点 %d     ·     内点 %d" % [_data.get("refs", 0), _data.get("inliers", 0)],
		"距上次确认     %.2f 秒" % _data.get("age", 0.0),
	]
	for i in range(lines.size()):
		_text(Vector2(x, 142+i*27), lines[i], 16)
	draw_line(Vector2(x, 247), Vector2(x+294, 247), Color(1, 1, 1, 0.22))
	var help := [
		"WASD 移动    F 漫步    空格 停止",
		"H 回家    T 往返    1 切换半径",
		"P 安全区    B 球体    R 重置",
		"右键标注出生点    按住 V 隐藏",
		"F11 全屏    Esc 退出    Tab 收起",
	]
	if _data.get("mode") == "replay":
		help = ["按固定轨迹回放", "橙圈 出生点    十字 宠物足点", "绿色圆点 参考特征", "B 切换球体    按住 V 隐藏", "F11 全屏    Esc 退出    Tab 收起"]
	if _data.has("world"):
		help[0] = "引导测试期间原地转向" if _data.world.guided else "WASD 按身体朝向移动"
		help[1] = "Z / X 左右转    空格 停止"
	if not _spatial.is_empty():
		help.append("G 切换视图    O 实景遮挡（实验）")
		var age := float(_spatial.get("age", -1.))
		help.append("几何观测距今 %.0f ms" % (age*1000.) if age >= 0. else "等待第一帧几何观测")
	for i in range(help.size()):
		_text(Vector2(x, 274+i*35), help[i], 16, MUTED)


func _draw() -> void:
	if _data.is_empty():
		_waiting_screen()
		return
	if _clean:
		return
	if _drawing:
		_contacts()
		_path(_vertices, MINT, true)
		_hint("已冻结    ·    画凸多边形围住出生点和宠物    左键加点（%d）    退格撤销    回车完成    P 取消" % _vertices.size(), MINT)
		return
	if _ball and _drawing_avatar:
		_sphere()
	elif _background != null:
		_occlude()
	if _data.has("world") and _data.world.has("peak") and _data.world.get("show_scores", true) and _drawing_avatar and _view == "rgb" and not _debug:
		_forecast(_data.world)
	if _data.has("target_xy") and _data.get("phase", "") not in ["pan","end"]:
		var goal = _data.target_xy
		var center := screen(goal[0], goal[1])
		var radius := 22. if _data.has("world") else 31.
		draw_arc(center, radius, 0, TAU, 56, INK, 6.0, true)
		draw_arc(center, radius, 0, TAU, 56, SUN, 2.8, true)
		draw_circle(center, 4., SUN, true, -1., true)
	_status()
	if _view == "walk":
		_walk_legend()
	if _debug:
		_diagnostics()
	if not _spatial.is_empty() and not _data.placed:
		_hint(_notice if not _notice.is_empty() else "预览中     调整好镜头后左键点选桌面出生点     点击后开始测试", MINT)
	elif not _notice.is_empty():
		_hint(_notice)
	elif str(_spatial.get("trial", "")) != "":
		_hint(str(_spatial.trial))
	elif _view != "rgb" and not _debug:
		_hint("G 切换视图     返回实景后可重新放置和标注     Tab 查看详情")
	elif not _data.placed:
		_hint("点击空白桌面放下宠物      ·      Tab 查看操作", MINT)
	elif _data.has("world") and not _debug:
		_hint("WASD 按身体朝向移动      Z / X 左右转 15°      空格 停止      R 重新放置      Tab 更多")
	elif not _debug and Time.get_ticks_msec() < _guide_until:
		if _data.get("mode") == "replay":
			_hint("固定轨迹回放      B 切换球体      Tab 定位详情")
		else:
			_hint("WASD 移动      F 漫步      H 回家      空格 停止      Tab 更多")
