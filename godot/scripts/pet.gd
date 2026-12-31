extends SubViewport
## An original little red fox. Local forward is +Z. One body length is two world units.
## The tracking origin is the ground between the feet, never the center of the silhouette.

const ANCHOR_UV := Vector2(0.5, 0.70)
const LENGTH_UV := 0.50
const CAMERA_SIZE := 2.0 / LENGTH_UV
const ELEVATION := 0.34
const RUSSET := Color("b64122")
const GINGER := Color("ee631f")
const HONEY := Color("ff9036")
const MILK := Color("ffe7bf")
const COCOA := Color("50262b")
const INK := Color("211822")
const JADE := Color("006e71")
const SEA := Color("1ca596")
const GOLD := Color("ffbd4a")

var _fox: Node3D
var _camera: Camera3D
var _classic_view: Transform3D
var _classic_size: Vector2i
var perspective := false
var _body: Node3D
var _head: Node3D
var _tail: Node3D
var _scarf: Node3D
var _ears: Array[Node3D] = []
var _eyes: Array[Node3D] = []
var _smiles: Array[Node3D] = []
var _legs: Array[Dictionary] = []
var _sphere := SphereMesh.new()
var _colors: Dictionary = {}
var _yaw := 0.0
var _speed := 0.0
var _state := "idle"
var _time := 0.0
var _phase := 0.0
var _pace := 0.0
var _walking := 0.0
var _rest := 0.0
var _look := 0.0
var _alert := 0.0
var _aim := 0.0
var _placed := false


func set_motion(heading: float, speed: float, state: String, pose: Dictionary = {}) -> void:
	var previous := perspective
	perspective = not pose.is_empty() and _place_camera(pose)
	if not perspective:
		if previous:
			_camera.set_orthogonal(CAMERA_SIZE, 0.05, 4000.)
			_camera.transform = _classic_view
			_fox.position = Vector3.ZERO
			size = _classic_size
		if is_finite(heading):
			_yaw = PI / 2.0 - heading
	_speed = maxf(speed, 0.0) if is_finite(speed) else 0.0
	_state = state
	if (not _placed or previous != perspective) and is_instance_valid(_fox):
		_fox.rotation.y = _yaw
		_placed = true


static func _vector(v: Array) -> Vector3:
	return Vector3(v[0], v[1], v[2]) if v.size() == 3 else Vector3.INF


func _place_camera(pose: Dictionary) -> bool:
	# Right, up and back are the camera's local axes in the shared desk frame.
	# The viewer never scales the fox mesh or its projected texture in this mode.
	var axes := Basis(_vector(pose.get("right", [])), _vector(pose.get("up", [])),
			_vector(pose.get("back", [])))
	var eye := _vector(pose.get("eye", []))
	var foot := _vector(pose.get("foot", []))
	var fov := float(pose.get("fov", 0.))
	var yaw := float(pose.get("yaw", NAN))
	if not (axes.is_finite() and eye.is_finite() and foot.is_finite() and is_finite(yaw)
			and fov >= 1. and fov < 179. and absf(axes.determinant()-1.) < 0.005
			and axes.z.dot(eye-foot) > 0.05):
		return false
	if not perspective:
		size = Vector2i(1280, 720)
	_camera.set_perspective(fov, 0.05, 4000.)
	_camera.transform = Transform3D(axes, eye)
	_fox.position = foot
	_yaw = yaw
	return true


func _ready() -> void:
	_sphere.radius = 1.0
	_sphere.height = 2.0
	_sphere.radial_segments = 24
	_sphere.rings = 14
	_stage()
	_fox = _joint(self, "FootAnchor", Vector3.ZERO)
	_fox.rotation.y = _yaw
	_shadow(_fox, 1.46, 2.13, 0.32)
	_body = _joint(_fox, "Chest", Vector3.ZERO)
	_ball(_body, Vector3(0, 0, -0.09), Vector3(.45, .455, .705), GINGER)
	_ball(_body, Vector3(0, -.12, .18), Vector3(.39, .34, .46), MILK)
	_tail = _joint(_body, "Brush", Vector3(0, -.02, -.62))
	_coat(_tail, "tail", 40, 32)
	_head = _joint(_body, "Head", Vector3.ZERO)
	_coat(_head, "face", 64, 96)
	_muzzle()
	_neckerchief()
	for side in [-1.0, 1.0]:
		_eye(side)
		_ear(side)
		_leg(side, true)
		_leg(side, false)
	_animate(0.0)


func _stage() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color.TRANSPARENT
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("fff0ed")
	env.ambient_light_energy = .46
	var atmosphere := WorldEnvironment.new()
	atmosphere.environment = env
	add_child(atmosphere)
	var camera := Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = CAMERA_SIZE
	var up := Vector3(0, cos(ELEVATION), -sin(ELEVATION))
	var back := Vector3(0, sin(ELEVATION), cos(ELEVATION))
	camera.transform = Transform3D(Basis(Vector3.RIGHT, up, back),
			up * ((ANCHOR_UV.y - .5) * CAMERA_SIZE) + back * 6.)
	_camera = camera
	_classic_view = camera.transform
	_classic_size = size
	add_child(camera)
	camera.current = true
	# The compatibility renderer blends in sRGB. Keep overlapping light below
	# clipping on the cream muzzle, especially on the upward facing surfaces.
	_light(Vector3(-3, 5, 4), Color("fff2dc"), .49, true)
	_light(Vector3(4, 2, 3), Color("c5ebff"), .15, false)
	_light(Vector3(2, 3, -5), Color("ffe5ac"), .36, false)


func _light(direction: Vector3, tint: Color, power: float, shadows: bool) -> void:
	var lamp := DirectionalLight3D.new()
	add_child(lamp)
	lamp.position = direction
	lamp.look_at(Vector3.ZERO)
	lamp.light_color = tint
	lamp.light_energy = power
	lamp.shadow_enabled = shadows
	lamp.shadow_opacity = .52
	lamp.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	lamp.directional_shadow_max_distance = 10.


func _joint(parent: Node, tag: String, at: Vector3) -> Node3D:
	var joint := Node3D.new()
	joint.name = tag
	joint.position = at
	parent.add_child(joint)
	return joint


func _material(tint: Color) -> StandardMaterial3D:
	if not _colors.has(tint):
		var mat := StandardMaterial3D.new()
		mat.albedo_color = tint
		mat.roughness = .46 if tint == INK else .90
		mat.metallic_specular = .15 if tint == INK else .045
		if tint == Color.WHITE:
			mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		_colors[tint] = mat
	return _colors[tint]


func _mesh(parent: Node, mesh: Mesh, mat: Material) -> MeshInstance3D:
	var part := MeshInstance3D.new()
	part.mesh = mesh
	part.material_override = mat
	parent.add_child(part)
	return part


func _ball(parent: Node, at: Vector3, radii: Vector3, tint: Color) -> MeshInstance3D:
	var part := _mesh(parent, _sphere, _material(tint))
	part.position = at
	part.scale = radii
	return part


func _shadow(parent: Node, width: float, depth: float, opacity: float) -> MeshInstance3D:
	var gradient := Gradient.new()
	gradient.offsets = PackedFloat32Array([0., .34, .70, 1.])
	var ink := Color("20101a")
	gradient.colors = PackedColorArray([Color(ink, opacity), Color(ink, opacity*.85),
			Color(ink, opacity*.32), Color(ink, 0.)])
	var tex := GradientTexture2D.new()
	tex.gradient = gradient
	tex.fill = GradientTexture2D.FILL_RADIAL
	tex.fill_from = Vector2(.5, .5)
	tex.fill_to = Vector2(1., .5)
	var mat := StandardMaterial3D.new()
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.albedo_texture = tex
	var floor_mesh := PlaneMesh.new()
	floor_mesh.size = Vector2(width, depth)
	var blob := _mesh(parent, floor_mesh, mat)
	blob.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return blob


# Closed rings with smooth normals. Paint follows the surface through every turn.
func _coat(parent: Node, kind: String, rows: int, sides: int) -> void:
	var points := PackedVector3Array()
	var normals := PackedVector3Array()
	var colors := PackedColorArray()
	var triangles := PackedInt32Array()
	for j in range(rows+1):
		var t := clampf(float(j)/rows, .0001, .9999)
		for k in range(sides):
			var a := TAU*k/sides
			var p: Vector3
			var color: Color
			if kind == "face":
				var y := -cos(PI*t)
				var r := sin(PI*t)
				var flare := .653 - .046*y + .051*exp(-pow((y+.32)*4., 2.))
				p = Vector3(r*sin(a)*flare, y*.548, r*cos(a)*.554-.034*y)
				var line := -.205 + .227*smoothstep(.09, .67, absf(p.x))
				line -= .22*smoothstep(.0, .39, -p.z)
				color = GINGER.lerp(HONEY, .6*smoothstep(.0, .53, p.y))
				color = MILK.lerp(color, smoothstep(line-.015, line+.015, p.y))
			elif kind == "tail":
				var r := .31*pow(sin(t*PI), .66)*(.72+.52*t)
				# Keep each ring perpendicular to the rising curve of the brush.
				var along := Vector3(0, 1.64-1.60*t, .06+2.12*t).normalized()
				var center := Vector3(0, .06*t+1.06*t*t, -1.64*t+.80*t*t)
				p = center + r*(Vector3.RIGHT*sin(a)+along*cos(a))
				var tip := .64+.056*cos(5.*a)
				color = RUSSET.lerp(GINGER, smoothstep(.1, .68, t))
				color = color.lerp(MILK, smoothstep(tip-.025, tip+.025, t))
			else:
				var r := pow(sin(PI*t), .52)*(1.30-1.14*t)
				p = Vector3(.259*r*sin(a), .645*t, .165*r*cos(a)-.073*t)
				if kind == "ear":
					color = GINGER.lerp(COCOA, smoothstep(.70, .74, t))
				else:
					color = Color("ffac8a").lerp(Color("943e45"), t)
			points.append(p)
			colors.append(color)
	for j in range(rows+1):
		for k in range(sides):
			var i := j*sides+k
			var right := j*sides+(k+1)%sides
			var left := j*sides+(k+sides-1)%sides
			var up := mini(rows, j+1)*sides+k
			var down := maxi(0, j-1)*sides+k
			normals.append((points[right]-points[left]).cross(points[up]-points[down]).normalized())
			if j < rows:
				triangles.append_array(PackedInt32Array([i, up, right, right, up, right+sides]))
	var arrays := []
	arrays.resize(Mesh.ARRAY_MAX)
	arrays[Mesh.ARRAY_VERTEX] = points
	arrays[Mesh.ARRAY_NORMAL] = normals
	arrays[Mesh.ARRAY_COLOR] = colors
	arrays[Mesh.ARRAY_INDEX] = triangles
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.vertex_color_is_srgb = true
	mat.roughness = .91
	mat.metallic_specular = .04
	_mesh(parent, mesh, mat)


func _ear(side: float) -> void:
	var ear := _joint(_head, "Ear", Vector3(side*.355, .278, -.078))
	_ears.append(ear)
	_coat(ear, "ear", 28, 28)
	var inner := _joint(ear, "Lining", Vector3(0, .055, .082))
	inner.scale = Vector3(.69, .743, .57)
	_coat(inner, "lining", 26, 24)
	for i in range(2):
		var tuft := _ball(ear, Vector3(side*(.026-.068*i), .145, .131),
				Vector3(.048, .102-.02*i, .045), MILK)
		tuft.rotation.z = side*(.57-i*.71)


func _eye(side: float) -> void:
	var orbit := _joint(_head, "Orbit", Vector3(.264*side, .034, .506))
	orbit.rotation.y = side*.36
	var eye := _joint(orbit, "Eye", Vector3.ZERO)
	_eyes.append(eye)
	_ball(eye, Vector3.ZERO, Vector3(.102, .125, .052), COCOA)
	_ball(eye, Vector3(0, .011, .008), Vector3(.098, .116, .054), INK)
	_ball(eye, Vector3(-.023, .052, .057), Vector3(.025, .027, .011), Color.WHITE)
	_ball(eye, Vector3(.024, -.022, .059), Vector3(.011, .011, .006), MILK)
	var closed := _joint(orbit, "Sleeping", Vector3.ZERO)
	_smiles.append(closed)
	for i in range(5):
		var a := (i-2)*.035
		_ball(closed, Vector3(a, a*a*4.-.015, .022), Vector3(.026, .013, .013), INK)
	var brow := _ball(orbit, Vector3(.01*side, .169, -.033), Vector3(.071, .034, .034), MILK)
	brow.rotation.z = -side*.31
	var cheek := _joint(_head, "Cheek", Vector3(.419*side, -.133, .435))
	cheek.rotation.y = side*.56
	_ball(cheek, Vector3.ZERO, Vector3(.097, .046, .033), Color("fc9c7a"))
	for i in range(3):
		_ball(cheek, Vector3((i-1)*.042, .007 if i!=1 else -.01, .033),
				Vector3(.010, .010, .006), MILK)


func _muzzle() -> void:
	_ball(_head, Vector3(0, -.231, .502), Vector3(.266, .174, .145), MILK)
	_ball(_head, Vector3(0, -.226, .649), Vector3(.069, .058, .011), COCOA)
	_ball(_head, Vector3(0, -.251, .658), Vector3(.043, .029, .008), Color("f58275"))
	for side in [-1., 1.]:
		_ball(_head, Vector3(.095*side, -.17, .555), Vector3(.146, .095, .12), MILK)
		var curl := _ball(_head, Vector3(.068*side, .51, -.025), Vector3(.09, .132, .105), HONEY)
		curl.rotation.z = -.76 if side < 0. else -.50
	_ball(_head, Vector3(0, -.113, .659), Vector3(.088, .061, .054), INK)
	_ball(_head, Vector3(-.015, -.088, .706), Vector3(.024, .009, .005), MILK)


func _neckerchief() -> void:
	_scarf = _joint(_body, "Kerchief", Vector3(0, .226, .295))
	var ring := TorusMesh.new()
	ring.inner_radius = .31
	ring.outer_radius = .542
	var cloth := _mesh(_scarf, ring, _material(JADE))
	cloth.scale = Vector3(1., .91, .862)
	cloth.rotation.x = .18
	var fold := _mesh(_scarf, ring, _material(SEA))
	fold.scale = Vector3(1.02, .75, .864)
	fold.position.y = .055
	fold.rotation.z = -.12
	_ball(_scarf, Vector3(0, -.131, .392), Vector3(.168, .162, .069), JADE)
	_ball(_scarf, Vector3(0, -.172, .455), Vector3(.097, .10, .046), GOLD)
	_ball(_scarf, Vector3(0, -.172, .50), Vector3(.019, .059, .009), MILK)
	_ball(_scarf, Vector3(0, -.172, .50), Vector3(.053, .019, .009), MILK)
	_ball(_scarf, Vector3(.438, -.02, -.151), Vector3(.115, .10, .136), SEA)
	for i in range(2):
		var flap := _ball(_scarf, Vector3(.464, -.092-.076*i, -.332+.095*i),
				Vector3(.060, .089, .203), SEA if i == 1 else JADE)
		flap.rotation.x = -.24-i*.68


func _leg(side: float, front: bool) -> void:
	var foot := _joint(_fox, "Paw", Vector3.ZERO)
	_ball(foot, Vector3(0, .1, .026), Vector3(.137, .098, .166), MILK)
	for i in range(3):
		_ball(foot, Vector3(.065*(i-1), .063, .119-absf(i-1)*.014),
				Vector3(.053, .057, .076), MILK)
	var r := .137 if front else .157
	var upper := _ball(_fox, Vector3.ZERO, Vector3.ONE, RUSSET)
	var sock := _ball(_fox, Vector3.ZERO, Vector3.ONE, COCOA)
	var blob := _shadow(_fox, .53, .62, .51)
	_legs.append({"side":side, "front":front, "radius":r, "upper":upper, "sock":sock,
			"foot":foot, "shadow":blob})


func _bone(part: Node3D, a: Vector3, b: Vector3, radius: float) -> void:
	var axis := a-b
	var rot := Quaternion(Vector3.UP, axis.normalized())
	part.transform = Transform3D(Basis(rot).scaled_local(Vector3(radius,
			axis.length()*.50+radius*.76, radius)), (a+b)*.5)


func _stride(leg: Dictionary, span: float) -> void:
	var side: float = leg.side
	var front: bool = leg.front
	var pair := .5 if side > 0. else 0.
	var gait := .5 + .14*(1.-smoothstep(.48, 1.26, _pace))
	var cycle := fposmod(_phase + pair + (0. if front else gait), 1.)
	var swing := clampf((cycle-.60)/.40, 0., 1.)
	var reach := .5-minf(cycle/.60, 1.)+smoothstep(0., 1., swing)
	var lift := pow(sin(swing*PI), 2.)*.135*_walking
	var z := .375 if front else -.375
	var x := side*(.222+.044*_rest)
	var toe := Vector3(x, lift, z+span*reach+_rest*(.26 if front else .042))
	leg.foot.position = toe
	leg.shadow.position = Vector3(toe.x, .003, toe.z+.03)
	leg.shadow.scale = Vector3.ONE*(1.-lift*2.3)
	var shoulder := _body.transform * Vector3(x, .01, z-.054)
	var wrist := toe+Vector3(0, .144, -.037)
	var axis := (shoulder-wrist).normalized()
	var bend := (Vector3.FORWARD if front else Vector3.BACK).slide(axis).normalized()
	var elbow := (shoulder+wrist)*.5 + bend*sqrt(maxf(.001,
			.096-shoulder.distance_squared_to(wrist)*.25))
	_bone(leg.upper, shoulder, elbow, leg.radius)
	_bone(leg.sock, elbow, wrist, .111)


func _process(delta: float) -> void:
	_animate(minf(delta, .08))


func _animate(dt: float) -> void:
	_time += dt
	var ease := 1.-exp(-7.*dt)
	_pace = lerpf(_pace, _speed if _state == "walk" else 0., ease)
	_walking = smoothstep(.015, .24, _pace)
	_rest = lerpf(_rest, float(_state == "rest"), 1.-exp(-3.9*dt))
	_look = lerpf(_look, float(_state == "look"), ease)
	_alert = lerpf(_alert, float(_state == "alert"), ease)
	_fox.rotation.y = lerp_angle(_fox.rotation.y, _yaw, 1.-exp(-11.*dt))
	var cadence := clampf(.90+1.18*_pace, .90, 4.4)
	_phase = fposmod(_phase+dt*cadence*_walking, 1.)
	var span := minf(.52, 1.2*_pace/cadence)*_walking
	var t := _time
	var breath := sin(2.68*t)
	var sway := sin(TAU*_phase)*_walking
	var bob := sin(2.*TAU*_phase-.8)*_walking
	_body.position = Vector3(.028*sway, .672+.016*breath+.036*bob-.348*_rest, 0.)
	_body.rotation = Vector3(.025*bob, .048*sway, -.048*sway)
	_head.position = Vector3(0, .617-.276*_rest+.058*_alert-.014*bob, .424+.137*_rest)
	_aim = lerpf(_aim, .085*sin(t*1.36)+_look*.52*tanh(2.*sin(t*1.67)), ease)
	_head.rotation = Vector3(-.16+.016*breath-.135*_alert+.265*_rest+.028*bob,
			_aim*(1.-_rest)-.045*sway, .034*sin(.98*t)+_look*.17*sin(1.83*t)+.02*sway)
	_scarf.rotation.y = .056*sin(t*2.2)+.126*sway
	_tail.rotation.y = .20+.42*sin(t*2.53)+.48*sway+.64*_rest
	_tail.rotation.x = -.065+.064*breath+.058*bob+.14*_alert-.75*_rest
	var blink := minf(absf(fposmod(t, 3.71)-2.63), absf(fposmod(t, 8.74)-1.08))
	var open := smoothstep(.023, .112, blink)*(1.-smoothstep(.36, .90, _rest))
	for i in range(2):
		var s := -1. if i==0 else 1.
		var flick := exp(-pow(12.*(fposmod(t+i*1.91, 4.7)-2.), 2.))
		_ears[i].rotation.z = -s*(.31+.48*_rest+.027*breath+.27*flick-.19*_alert)+.085*_aim
		_ears[i].rotation.x = -.10+.055*bob-.12*_look*s+.26*_rest
		_eyes[i].scale.y = maxf(.025, open)
		_eyes[i].visible = open > .10
		_smiles[i].visible = open <= .10
	for leg in _legs:
		_stride(leg, span)
