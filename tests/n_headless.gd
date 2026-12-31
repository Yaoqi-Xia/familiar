extends SceneTree
## Run from the repository root with python -B -m unittest tests.test_n_godot
## Drive the production main scene using synthetic input in design-space pixels.

var app
var phase := 0
var started := 0
var frozen_at := 0
var last_id := 0


func _initialize() -> void:
	started = Time.get_ticks_msec()
	var args := OS.get_cmdline_user_args()
	var index := args.find("--last-id")
	if index >= 0:
		last_id = args[index+1].to_int()
	app = load("res://main.tscn").instantiate()
	root.add_child(app)


func key(code: Key, pressed := true) -> void:
	var event := InputEventKey.new()
	event.keycode = code
	event.pressed = pressed
	app._input(event)


func click(where: Vector2, button := MOUSE_BUTTON_LEFT) -> void:
	var event := InputEventMouseButton.new()
	event.position = where
	event.button_index = button
	event.pressed = true
	app._input(event)


func _process(_dt: float) -> bool:
	var now := Time.get_ticks_msec()
	if now - started > 30000:
		push_error("Presentation test timed out in phase %d" % phase)
		quit(3)
		return false
	var frame := int(app._frame.get("id", -1))
	if last_id > 0:
		if frame == last_id:
			key(KEY_Q)
		return false
	if frame == 1 and phase == 0:
		assert(not app._avatar.visible and app._rgb.visible)
		assert(app._texture.get_width() == 640)
		click(Vector2(641, 361))
		phase = 1
	elif frame == 2 and phase == 1:
		assert(app._avatar.visible and app._texture.get_width() == 1280)
		var foot: Vector2 = app._avatar.position + app._avatar.size * app._pet.ANCHOR_UV
		assert(foot.distance_to(Vector2(641, 361)) < 0.01)
		key(KEY_TAB)
		key(KEY_B)
		assert(app._hud._debug and not app._avatar.visible)
		key(KEY_W)
		key(KEY_D)
		key(KEY_W, false)
		key(KEY_D, false)
		key(KEY_H)
		phase = 2
	elif frame == 3 and phase == 2:
		key(KEY_B)
		key(KEY_V)
		assert(not app._avatar.visible)
		click(Vector2(11, 31))
		key(KEY_V, false)
		click(Vector2(21, 41), MOUSE_BUTTON_RIGHT)
		key(KEY_P)
		click(Vector2(101, 101))
		click(Vector2(301, 101))
		click(Vector2(281, 201))
		click(Vector2(281, 301))
		key(KEY_BACKSPACE)
		assert(app._drawing and app._vertices.size() == 3)
		frozen_at = now
		phase = 3
	elif phase == 3 and now - frozen_at > 300:
		assert(frame == 3)
		key(KEY_ENTER)
		assert(not app._drawing)
		phase = 4
	elif frame == 4 and phase == 4:
		for code in [KEY_R, KEY_T, KEY_SPACE, KEY_F, KEY_1]:
			key(code)
		phase = 5
	elif phase == 5 and app._frame.is_empty():
		assert(not app._avatar.visible and not app._rgb.visible)
		phase = 6
	elif frame == 5 and phase == 6:
		assert(app._avatar.visible and app._rgb.visible)
		phase = 7
		key(KEY_Q)
	return false
