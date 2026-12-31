extends SceneTree
## Receives deterministic production shadow packets from tests/test_p_session.py.
## No camera, sockets, image recording or visible window.

var app
var started := 0


func _initialize() -> void:
	started = Time.get_ticks_msec()
	app = load("res://main.tscn").instantiate()
	root.add_child(app)
	app.set_process(false)
	_check.call_deferred()


func _process(_dt: float) -> bool:
	if Time.get_ticks_msec() - started > 5000:
		quit(3)
	return false


func _error(fox: Node3D, target: Vector3) -> float:
	# The model's local +Z runs from its tail to its muzzle.
	return rad_to_deg(fox.global_basis.z.angle_to(target))


func _check() -> void:
	app._pet.set_process(false)
	var args := OS.get_cmdline_user_args()
	var frames: Array = JSON.parse_string(FileAccess.get_file_as_string(args[0]))
	var fox: Node3D = app._pet._fox
	var results := []
	for frame in frames:
		app._frame = frame
		app._refresh()
		assert(app._pet.perspective and app._avatar.visible)
		var target := Vector3(frame.forward[0], 0., -frame.forward[1])
		var pos := Vector3(frame.motion[0], 0., -frame.motion[1])
		assert(fox.global_position.distance_to(2.*pos) < 0.0001)
		assert(app._pet.get_camera_3d().global_position.distance_to(
			Vector3(frame.pose3d.eye[0], frame.pose3d.eye[1], frame.pose3d.eye[2])) < 0.0001)
		for i in range(12):
			app._pet._process(1./60.)
		var lag := _error(fox, target)
		assert(lag < 2.1)
		var axis: Vector3 = app._pet._head.global_position - app._pet._tail.global_position
		assert(axis.normalized().dot(target) > 0.8)
		var settled: Variant = null
		if frame.settle:
			for i in range(60):
				app._pet._process(1./60.)
			settled = _error(fox, target)
			assert(settled < 0.001)
		results.append({"phase": frame.phase, "after_200ms_deg": lag, "after_hold_deg": settled})
	var file := FileAccess.open(args[1], FileAccess.WRITE)
	file.store_string(JSON.stringify(results))
	file.close()
	quit(0)
