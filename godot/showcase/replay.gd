extends Control
## Play recorded estimator outputs without starting the model, camera or transport.

const HZ := 15.0
const TRACKS := ["D", "W", "A"]
const METHODS := ["M6-D   /   smooth", "M5-W   /   hard switch", "M0   /   adjacent"]
const INK := Color("10212bea")
const ICE := Color("a1f5df")
const SUN := Color("ffcb76")
const HINT := Color("c0ccd3")

@onready var pet = $Pet
var archive := ZIPReader.new()
var poses: Array
var image: ImageTexture
var index := -1
var method := 0
var clock := 0.0
var paused := false
var inspect := false


func _ready() -> void:
	if archive.open("res://showcase/desk.zip") != OK:
		_fail("Cannot open showcase/desk.zip")
		return
	var data = JSON.parse_string(archive.read_file("poses.json").get_string_from_utf8())
	if not data is Array or data.size() != 180:
		_fail("Expected 180 samples in poses.json")
		return
	poses = data
	_show_frame(0)


func _fail(reason: String) -> void:
	set_process(false)
	push_error(reason)
	get_tree().quit(1)


func _show_frame(next: int) -> void:
	if next != index:
		var frame := Image.new()
		if frame.load_jpg_from_buffer(archive.read_file("%03d.jpg" % next)) != OK:
			_fail("Cannot load replay frame %d" % next)
			return
		if image == null:
			image = ImageTexture.create_from_image(frame)
		else:
			image.update(frame)
		index = next
	var row: Dictionary = poses[index]
	pet.set_motion(row.heading, row.speed, row.state)
	queue_redraw()


func _process(dt: float) -> void:
	if not paused:
		clock = fposmod(clock + dt * HZ, poses.size())
		if int(clock) != index:
			_show_frame(int(clock))


func _input(event: InputEvent) -> void:
	if not event is InputEventKey or not event.pressed or event.echo or index < 0:
		return
	match event.keycode:
		KEY_ESCAPE:
			get_tree().quit()
		KEY_SPACE:
			paused = not paused
		KEY_LEFT, KEY_RIGHT:
			paused = true
			clock = posmod(index + (1 if event.keycode == KEY_RIGHT else -1), poses.size())
		KEY_T:
			inspect = not inspect
		KEY_M:
			method = (method + 1) % TRACKS.size()
			inspect = true
		KEY_R:
			clock = 0.0
			paused = false
		_:
			return
	pet.set_process(not paused)
	_show_frame(int(clock))


func _point(key: String) -> Vector2:
	var pair: Array = poses[index][key]
	return Vector2(pair[0], pair[1])


func _caption(x: float, y: float, text: String, color: Color, px: int = 17) -> void:
	draw_string(ThemeDB.fallback_font, Vector2(x, y), text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, color)


func _draw() -> void:
	if index < 0:
		return
	draw_texture_rect(image, Rect2(Vector2.ZERO, size), false)
	var estimated := _point(TRACKS[method])
	var truth := _point("label")
	var foot := estimated * 2.0 + Vector2.ONE
	var side: float = 2.0 * poses[index].size / pet.LENGTH_UV
	draw_texture_rect(pet.get_texture(), Rect2(foot - pet.ANCHOR_UV * side, Vector2.ONE * side), false)
	draw_rect(Rect2(0, 0, 1280, 62), INK)
	_caption(30, 40, "Familiar", Color.WHITE, 24)
	_caption(158, 39, "Simulation replay    /    007-N    /    8-body-length route", HINT)
	_caption(772, 39, METHODS[method], ICE)
	_caption(1090, 39, "Error   %.2f px" % estimated.distance_to(truth), Color.WHITE)
	if inspect:
		var target := truth * 2.0 + Vector2.ONE
		draw_line(foot, target, Color.WHITE, 2.0, true)
		draw_arc(target, 8, 0, TAU, 32, SUN, 3, true)
		draw_circle(foot, 4, ICE)
		draw_rect(Rect2(28, 79, 332, 42), INK)
		_caption(42, 106, "Dot   Estimate", ICE)
		_caption(188, 106, "Ring   Simulator", SUN)
	draw_rect(Rect2(0, 662, 1280, 58), INK)
	draw_rect(Rect2(0, 659, 1280.0 * (index + 1) / poses.size(), 3), ICE)
	_caption(30, 697, "%03d / %03d" % [index + 1, poses.size()], ICE)
	_caption(173, 697, "Space   " + ("Play" if paused else "Pause"), Color.WHITE)
	_caption(366, 697, "Left / Right   Step          M   Tracker          T   Targets          R   Restart          Esc   Exit", HINT)
