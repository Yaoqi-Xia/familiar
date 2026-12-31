extends SceneTree
## Godot --headless --path godot --script ../tests/o6_headless.gd
## Exercise the production viewer with analytic camera poses and no sensor inputs.

var app
var started := 0
var worst := 0.0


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


func _project(point: Vector3, expected: Vector2) -> void:
	var camera: Camera3D = app._pet.get_camera_3d()
	var actual := camera.unproject_position(point)
	worst = maxf(worst, actual.distance_to(expected))
	assert(actual.distance_to(expected) < 0.002, "Projection %s expected %s" % [actual, expected])


func _set_view(pose: Dictionary) -> void:
	app._frame.pose3d = pose
	app._refresh()
	assert(app._avatar.visible)
	assert(app._avatar.position == Vector2.ZERO)
	assert(app._avatar.size == Vector2(1280, 720))
	assert(app._pet.size == Vector2i(1280, 720))
	assert(app._pet.get_camera_3d().projection == Camera3D.PROJECTION_PERSPECTIVE)
	assert(app._pet._fox.scale.is_equal_approx(Vector3.ONE))


func _check() -> void:
	app._frame = {"id": 1, "placed": true, "visible": true, "size": 24.,
			"x": 363.5, "y": 211.5, "heading": 0., "speed": 0., "state": "idle",
			"spatial": {"view": "rgb"}, "perspective": {"mode": "3d", "pitch": 0., "zoom": 1.}}
	var classic: Transform3D = app._pet.get_camera_3d().transform
	var center := Vector2(640., 360.)
	var pose := {"right": [1., 0., 0.], "up": [0., 1., 0.], "back": [0., 0., 1.],
			"eye": [0., 0., 24.], "foot": [0., 0., 0.], "fov": 90., "yaw": -PI/2.}
	_set_view(pose)
	var fox: Node3D = app._pet._fox
	assert(is_equal_approx(fox.rotation.y, -PI/2.))
	_project(fox.global_position, center)
	# At 90 degrees the focal length is 360 px. Halving distance doubles width.
	_project(fox.global_position + Vector3.RIGHT*2., center + Vector2(30., 0.))
	pose.eye = [0., 0., 12.]
	_set_view(pose)
	_project(fox.global_position + Vector3.RIGHT*2., center + Vector2(60., 0.))
	_project(Vector3(2., 2., 4.), center + Vector2(90., -90.))
	pose.foot = [2., 0., -6.]
	_set_view(pose)
	_project(fox.global_position, center + Vector2(40., 0.))
	# Look straight down with camera up pointing toward world -Z.
	pose.eye = [0., 12., 0.]
	pose.up = [0., 0., -1.]
	pose.back = [0., 1., 0.]
	_set_view(pose)
	_project(fox.global_position, center + Vector2(60., -180.))
	# The same foot seen from the right side with a different focal length.
	pose.eye = [18., 0., 0.]
	pose.right = [0., 0., -1.]
	pose.up = [0., 1., 0.]
	pose.back = [1., 0., 0.]
	pose.fov = rad_to_deg(2.*atan(0.5))
	_set_view(pose)
	_project(fox.global_position, center + Vector2(270., 0.))
	_project(fox.global_position + Vector3.UP, center + Vector2(270., -45.))
	# No stale camera or translated body may survive the old rendering mode.
	app._frame.erase("pose3d")
	app._frame.perspective.mode = "classic"
	app._refresh()
	assert(app._pet.size == Vector2i(512, 512))
	assert(app._pet.get_camera_3d().projection == Camera3D.PROJECTION_ORTHOGONAL)
	assert(app._pet.get_camera_3d().transform.is_equal_approx(classic))
	assert(fox.position == Vector3.ZERO)
	assert(is_equal_approx(fox.rotation.y, PI/2.))
	var anchor: Vector2 = app._avatar.position + app._avatar.size * app._pet.ANCHOR_UV
	assert(anchor == Vector2(728., 424.))
	_set_view(pose)
	app._frame.pose3d = {"foot": []}
	app._refresh()
	assert(not app._pet.perspective)
	print("007-O6 viewer passed. Maximum projection error %.6f canvas px." % worst)
	quit(0)
