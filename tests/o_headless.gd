extends SceneTree
## Synthetic packets exercise the production 007-O view without opening a window.

var app
var seen := 0
var started := 0


func _initialize() -> void:
	started = Time.get_ticks_msec()
	app = load("res://main.tscn").instantiate()
	root.add_child(app)


func press(code: Key) -> void:
	var event := InputEventKey.new()
	event.keycode = code
	event.pressed = true
	app._input(event)


func place() -> void:
	var event := InputEventMouseButton.new()
	event.position = Vector2(611., 405.)
	event.button_index = MOUSE_BUTTON_LEFT
	event.pressed = true
	app._input(event)


func _process(_dt: float) -> bool:
	if Time.get_ticks_msec()-started > 12000:
		push_error("007-O timed out at packet %d" % seen)
		quit(3)
		return false
	var i := int(app._frame.get("id", 0))
	if i <= seen:
		return false
	assert(i == seen+1)
	seen = i
	var hud = app._hud
	match i:
		1:
			assert(not app._avatar.visible and app._rgb.visible)
			press(KEY_G)
			press(KEY_O)
			place()
		2:
			assert(app._avatar.visible)
			assert(hud._view == "rgb" and hud._background == null)
			press(KEY_O)
		3:
			assert(hud._background == app._texture)
			assert(hud.occluder_rect([-1, -2, 7, 9]) == Rect2(0, 0, 7, 9))
			assert(hud.occluder_rect([635, 350, 660, 399]) == Rect2(635, 350, 5, 10))
			assert(not hud.occluder_rect([32, 100, 31, 110]).has_area())
			assert(not hud.occluder_rect([]).has_area())
			press(KEY_G)
		4, 5, 6, 7, 8:
			assert(hud._view == ["depth", "normal", "height", "walk", "cloud"][i-4])
			assert(app._avatar.visible == (hud._view == "walk"))
			assert(hud._background == null)
			place()
			press(KEY_P)
			assert(not app._drawing)
			press(KEY_TAB)
			press(KEY_G)
		9:
			assert(app._avatar.visible and hud._background == app._texture)
			press(KEY_B)
			assert(not app._avatar.visible and hud._drawing_avatar)
			press(KEY_B)
			place()
		10:
			assert(hud._spatial.is_empty() and hud._background == null)
			assert(hud._view == "rgb" and app._avatar.visible)
			press(KEY_G)
			press(KEY_O)
			press(KEY_Q)
	return false
