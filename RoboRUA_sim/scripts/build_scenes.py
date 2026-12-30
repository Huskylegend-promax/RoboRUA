"""Build standalone Isaac Sim stages from each task's local layout and assets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, sys, math
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((ROOT / 'scene_manifest.json').read_text(encoding='utf-8'))
TASKS = [item['id'] for item in MANIFEST['scenes']]
if __name__ == "__main__":
    requested = sys.argv[1:] or TASKS
    unknown = set(requested).difference(TASKS)
    if unknown:
        raise SystemExit(f"Unknown scene IDs: {sorted(unknown)}")
    del sys.argv[1:]
    from isaacsim import AppFramework
    app = AppFramework(argv=["--no-window", "--ext-folder", os.environ["ISAAC_PATH"] + "/extscache",
                             "--ext-folder", os.environ["ISAAC_PATH"] + "/exts", "--enable", "omni.physx",
                             "--/app/extensions/registryEnabled=false", "--/app/settings/persistent=false"])
from pxr import Gf, Sdf, Usd, UsdGeom as G, UsdLux, UsdPhysics as P, PhysxSchema as X, UsdShade as Sh, Vt
from omni.physx.scripts import deformableUtils
from special_objects import add_special_objects
from seed_layout import ASSETS, EXTRA, object_path, material_path


def asset_ref(file):
    return str(file) if Path(file).is_absolute() else './assets/' + file

def stage_for(path):
    s=Usd.Stage.CreateInMemory()
    s.GetRootLayer().Export(str(path))
    s=Usd.Stage.Open(str(path))
    G.SetStageUpAxis(s,'Z')
    G.SetStageMetersPerUnit(s,1)
    P.SetStageKilogramsPerUnit(s,1)
    s.SetDefaultPrim(G.Xform.Define(s,'/World').GetPrim())
    s.SetTimeCodesPerSecond(60)
    s.SetEndTimeCode(3600000)
    return s

def pose(p,pos,ori=(1,0,0,0),scale=(1,1,1)):
    xf=G.Xformable(p)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(opSuffix='layout').Set(Gf.Vec3d(*pos))
    xf.AddOrientOp(opSuffix='layout').Set(Gf.Quatf(*ori).GetNormalized())
    if tuple(scale)!=(1,1,1):
        xf.AddScaleOp(opSuffix='layout').Set(Gf.Vec3f(*scale))

def ref(s,path,file,pos,ori=(1,0,0,0),scale=(1,1,1)):
    p=G.Xform.Define(s,path).GetPrim()
    p.GetReferences().AddReference(asset_ref(file))
    if not p.GetChildren(): raise RuntimeError(file)
    pose(p,pos,ori,scale)
    return p

def visual_mat(s,name,image):
    mat=Sh.Material.Define(s,'/World/Looks/'+name)
    def shader(n,ident):
        sh=Sh.Shader.Define(s,mat.GetPath().AppendChild(n))
        sh.CreateIdAttr(ident)
        return sh
    if Path(image).suffix == '.mdl':
        mdl = Sh.Shader.Define(s, mat.GetPath().AppendChild('MDL'))
        mdl.SetSourceAsset(Sdf.AssetPath(str(image)), 'mdl')
        # Two supplied modules declare a base material under another name.
        module = Path(image).stem
        entry = {'Rug_Carpet': 'Rug_Carpet_Base', 'Caoutchouc': 'Rubber'}.get(module, module)
        mdl.SetSourceAssetSubIdentifier(entry, 'mdl')
        outlet = mdl.CreateOutput('out', Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput('mdl').ConnectToSource(outlet)
        return mat
    surf=shader('Surface','UsdPreviewSurface')
    tex=shader('Color','UsdUVTexture')
    st=shader('Coordinates','UsdPrimvarReader_float2')
    st.CreateInput('varname',Sdf.ValueTypeNames.String).Set('st')
    tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(asset_ref(image)))
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(),'result')
    for axis in 'ST':tex.CreateInput('wrap'+axis,Sdf.ValueTypeNames.Token).Set('repeat')
    surf.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
    surf.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.63)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),'surface')
    return mat

def friction(s,p,value):
    mat=Sh.Material.Define(s,'/World/Looks/Friction'+str(round(100*value)))
    api=P.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(value)
    api.CreateDynamicFrictionAttr(value)
    api.CreateRestitutionAttr(0.)
    Sh.MaterialBindingAPI.Apply(p).Bind(mat,Sh.Tokens.strongerThanDescendants,'physics')

def contact(p,offset=.001):
    a=X.PhysxCollisionAPI.Apply(p)
    a.CreateContactOffsetAttr().Set(offset)
    a.CreateRestOffsetAttr().Set(0.)

def cube(s,path,pos,size,color=(.13,.15,.17),collide=True):
    c=G.Cube.Define(s,path)
    c.CreateSizeAttr(1.)
    pose(c.GetPrim(),pos,scale=size)
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        P.CollisionAPI.Apply(c.GetPrim())
        contact(c.GetPrim())
    return c

def slab(s,name,pos,size,image,repeat,mu):
    m=G.Mesh.Define(s,'/World/'+name)
    x,y,z=[a/2 for a in size]
    pts=[(-x,-y,-z),(x,-y,-z),(x,y,-z),(-x,y,-z),(-x,-y,z),(x,-y,z),(x,y,z),(-x,y,z)]
    m.CreatePointsAttr(pts)
    m.CreateFaceVertexCountsAttr([4]*6)
    m.CreateFaceVertexIndicesAttr([0,3,2,1,4,5,6,7,0,1,5,4,1,2,6,5,2,3,7,6,3,0,4,7])
    m.CreateSubdivisionSchemeAttr('none')
    m.CreateExtentAttr([(-x,-y,-z),(x,y,z)])
    m.AddTranslateOp().Set(Gf.Vec3d(*pos))
    uv=G.PrimvarsAPI(m).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,G.Tokens.faceVarying)
    uv.Set([uv for h in [repeat,repeat,z/x,z/y,z/x,z/y] for uv in [(0,0),(repeat,0),(repeat,h),(0,h)]])
    p=m.GetPrim()
    Sh.MaterialBindingAPI.Apply(p).Bind(visual_mat(s,name,image))
    P.CollisionAPI.Apply(p)
    P.MeshCollisionAPI.Apply(p).CreateApproximationAttr('boundingCube')
    contact(p)
    friction(s,p,mu)

def cam(s,name,eye,target,fl,ap=(20.955,15.716)):
    c=G.Camera.Define(s,'/World/Cameras/'+name)
    c.CreateFocalLengthAttr(fl)
    c.CreateHorizontalApertureAttr(ap[0])
    c.CreateVerticalApertureAttr(ap[1])
    c.CreateClippingRangeAttr(Gf.Vec2f(.005,30))
    c.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())

def overview(task):
    """Frame the work surface from a side where the robot clears the props."""
    if task in ('match_and_pick_from_conveyor', 'pick_from_conveyor_by_image'):
        return (.85, 1.52, 1.82), (-.38, -.1, 1.01), 15.85
    if task in ('play_tic_tac_toe', 'make_kong', 'imitate_sorting_sequence'):
        return (1.59, -.75, 1.71), (0, -.06, 1.055), 17.5
    if task == 'put_bottles_into_dustbin':
        return (-1.40, 1.30, 1.74), (-.12, -.05, .945), 17.0
    if task in ('solve_equation', 'arrange_largest_number'):
        return (1.28, -.56, 2.18), (0, -.115, 1.015), 17.9
    if task in ('press_by_number', 'organize_table', 'insert_key'):
        return (1.15, -1.27, 2.08), (0, -.05, 1.02), 17.8
    if task in ('fill_egg_holder', 'pour_by_language', 'make_toast'):
        return (-1.47, -.49, 2.15), (0, -.11, 1.035), 17.9
    if task in ('push_T', 'hang_mugs', 'sweep_blocks', 'plug_in_charger',
                'classify_objects', 'classify_objects_by_language', 'fill_pen_holder',
                'play_Xylophone', 'play_stacking_toy'):
        return (.68, 1.28, 2.02), (0, -.155, 1.095), 17.7
    return (1.45, .95, 1.69), (0, -.096, 1.09), 18.4


def conveyor(s,p):
    track=p.GetChild('ConveyorTrack')
    track.GetChild('ConveyorBeltGraph').SetActive(False)
    p.GetChild('Cube').SetActive(False)
    frame=track.GetChild('SM_ConveyorBelt_A09_02')
    P.MeshCollisionAPI(frame).CreateApproximationAttr().Set('none')
    contact(frame)
    belt=track.GetChild('Belt')
    belt.RemoveAPI(P.CollisionAPI)
    belt.RemoveAPI(P.MeshCollisionAPI)
    belt.GetAttribute('xformOp:translate').Set(Gf.Vec3d(-1.965605,0,.71019))
    pad=cube(s,str(belt.GetPath())+'/Surface',(0,0,0),(3.92,.90,.01562))
    pad.CreateVisibilityAttr('invisible')
    friction(s,pad.GetPrim(),.9)
    sv=X.PhysxSurfaceVelocityAPI.Apply(belt)
    sv.CreateSurfaceVelocityEnabledAttr().Set(True)
    sv.CreateSurfaceVelocityLocalSpaceAttr().Set(False)
    sv.CreateSurfaceVelocityAttr().Set(Gf.Vec3f(.1,0,0))
    cube(s,'/World/Mounts/Rail',(0,-.505,.74),(1.34,.27,.05))
    for x in [-.61,.61]:cube(s,'/World/Mounts/'+('L' if x<0 else 'R'),(x,-.51,.3825),(.055,.055,.665))

def cloth(s,p,obj, native):
    # Weld seam duplicates without changing face-varying UV coordinates.
    mesh=G.Mesh(p.GetChild('mesh'))
    verts,indices=np.unique(np.array(mesh.GetPointsAttr().Get()),axis=0,return_inverse=True)
    faces=indices.reshape(-1)[np.array(mesh.GetFaceVertexIndicesAttr().Get())].astype('int32')
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(verts))
    mesh.CreateFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces))
    mesh.GetNormalsAttr().Block()
    mesh.CreateDoubleSidedAttr(True)
    for child in p.GetChildren():
        if child!=mesh.GetPrim():child.SetActive(False)
    for child in mesh.GetPrim().GetChildren():child.SetActive(False)
    prim=mesh.GetPrim()
    if not deformableUtils.set_physics_surface_deformable_body(s,prim.GetPath()):raise RuntimeError('cloth')
    prim.ApplyAPI('PhysxSurfaceDeformableBodyAPI')
    for key,val in [('solverPositionIterationCount',32),('selfCollision',True),('selfCollisionFilterDistance',.006),('linearDamping',.3),('maxLinearVelocity',5.)]:
        prim.GetAttribute('physxDeformableBody:'+key).Set(val)
    if native:
        # Reuse the native USD's UV transform and fabric maps for this draw.
        visual = obj['visual']['visual_usd_path'].removeprefix('$Robodojo_ASSETS/')
        mat = Sh.Material.Define(s, '/World/Looks/Fabric')
        mat.GetPrim().GetReferences().AddReference(str(ASSETS / visual))
    else:
        mat=visual_mat(s,'Fabric','fabric.jpg')
    if not deformableUtils.add_surface_deformable_material(s,mat.GetPath(),density=240.,static_friction=.6,dynamic_friction=.5,youngs_modulus=2e5,poissons_ratio=.3,surface_thickness=.001,surface_stretch_stiffness=180.,surface_shear_stiffness=65.,surface_bend_stiffness=.0002):
        raise RuntimeError('fabric')
    P.MassAPI.Apply(prim).CreateMassAttr(obj['physics']['mass'])
    Sh.MaterialBindingAPI.Apply(prim).Bind(mat,Sh.Tokens.strongerThanDescendants)
    Sh.MaterialBindingAPI(prim).Bind(mat,Sh.Tokens.strongerThanDescendants,'physics')
    contact(prim,.003)
    X.PhysxCollisionAPI(prim).CreateRestOffsetAttr().Set(.001)

def socket_contacts(stage, root):
    """Model the three pairs of blade slots without sealing the open CAD shell."""
    def box(name, left, right, front, back, low, high):
        # Dimensions measured in millimetres in the power strip's local frame.
        center = ((left+right)/2000, (front+back)/2000, (low+high)/2000)
        size = ((right-left)/1000, (back-front)/1000, (high-low)/1000)
        shape = cube(stage, str(root.GetPath()) + '/Contacts/' + name, center, size)
        shape.CreateVisibilityAttr('invisible')
        contact(shape.GetPrim(), .0001)

    box('Base', -78.5, 78.5, -18.1, 18.1, .8, 4.8)
    box('Front', -78.5, 78.5, -18.1, 2.95, 4.8, 20.15)
    box('Back', -78.5, 78.5, 9.85, 18.1, 4.8, 20.15)
    box('Switch', -60.27, -53.19, -7.7, 8.24, 20.15, 21.57)
    edge = -78.5
    for index, center in enumerate((-35.455, -23.585, 1.095, 12.965, 37.635, 49.505)):
        box(f'Web{index}', edge, center - .90, 2.95, 9.85, 4.8, 20.15)
        edge = center + .90
    box('End', edge, 78.5, 2.95, 9.85, 4.8, 20.15)


def place(s,kind,o, native):
    cat=o['category']
    if cat=='camera_stand':return
    path='/World/'+kind+'/'+o['label']
    if native:
        source = 'Clutter' if o.get('type') == 'cluttered' else kind
        file = object_path(source, cat, o['category_idx'])
    else:
        file=f"{cat}_{o['category_idx']:05d}.usdz" if cat!='photo' else 'photo/object.usd'
    p=ref(s,path,file,o['default_pos'],o['default_ori'],o['scale'])
    if kind=='Dynamic':return conveyor(s,p)
    if kind=='Garment':return cloth(s,p,o,native)
    if kind=='Rigid':
        # Some USDZ files (the bottle and power strip) store a body on
        # each part. The layout describes one movable rigid assembly.
        for part in Usd.PrimRange(p):
            if part != p and part.HasAPI(P.RigidBodyAPI):
                part.RemoveAPI(P.RigidBodyAPI)
                if part.HasAPI(P.ArticulationRootAPI):
                    part.RemoveAPI(P.ArticulationRootAPI)
        P.RigidBodyAPI.Apply(p).CreateRigidBodyEnabledAttr().Set(True)
        P.RigidBodyAPI(p).CreateKinematicEnabledAttr().Set(False)
        P.MassAPI.Apply(p).CreateMassAttr().Set(o['physics']['mass'])
        X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0)
        friction(s, p, o['physics'].get('static_friction', .5))
    elif cat == 'xylophone':
        P.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr().Set(True)
        X.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0)
    elif p.HasAPI(P.RigidBodyAPI):
        p.RemoveAPI(P.RigidBodyAPI)
    colliders = [child for child in Usd.PrimRange(p) if child.HasAPI(P.CollisionAPI)]
    if kind == 'Rigid' and not colliders:
        raise ValueError(f'{path} has no collision geometry in {file}')
    if cat == 'socket':
        for child in colliders:
            child.RemoveAPI(P.CollisionAPI)
            child.RemoveAPI(P.MeshCollisionAPI)
            child.RemoveAPI(X.PhysxSDFMeshCollisionAPI)
        socket_contacts(s, p)
        return
    for child in colliders:
        if cat in ('egg_basket', 'egg'):
            # Retain the basket's authored mesh simplification and the egg's
            # convex hull. Use PhysX's metre-scale 2 cm contact generation
            # margin for this woven surface. The actual rest offset is zero.
            contact(child, .02)
            continue
        if kind=='Geometry' and child.IsA(G.Mesh):
            P.MeshCollisionAPI.Apply(child).CreateApproximationAttr().Set('none')
        if kind=='Rigid' and child.GetAttribute('physics:approximation').Get()=='sdf':
            if cat == 'charger':
                # Each blade is already a separate mesh in the source asset.
                P.MeshCollisionAPI(child).CreateApproximationAttr().Set('convexHull')
                contact(child, .0001)
                continue
            if cat == 'stackingblocks':
                X.PhysxSDFMeshCollisionAPI.Apply(child).CreateSdfResolutionAttr().Set(192)
                contact(child, .0003)
                continue
            if cat not in ('key', 'factory_nut'):
                # The T pieces have authored box proxies. Numerals need
                # mesh contacts even when SDF cooking is unavailable.
                if P.CollisionAPI(child).GetCollisionEnabledAttr().Get():
                    P.MeshCollisionAPI(child).CreateApproximationAttr().Set('convexDecomposition')
                contact(child)
                continue
            # The original key and nut assets include convex proxies alongside the detailed mesh.
            variants=p.GetVariantSets().AddVariantSet('contactMesh')
            for mode,enabled in [('convex',False),('sdf',True)]:
                variants.AddVariant(mode)
                variants.SetVariantSelection(mode)
                with variants.GetVariantEditContext():
                    P.CollisionAPI(child).CreateCollisionEnabledAttr().Set(enabled)
                    if enabled:
                        X.PhysxSDFMeshCollisionAPI.Apply(child).CreateSdfResolutionAttr().Set(256)
                    else:
                        child.RemoveAPI(P.CollisionAPI)
                        child.RemoveAPI(P.MeshCollisionAPI)
                        child.RemoveAPI(X.PhysxSDFMeshCollisionAPI)
            variants.SetVariantSelection('convex')
        contact(child,.0005 if cat in ['key','factory_nut','factory_bolt','key_slot'] else .001)

def robot(s,model,side,x,y,yaw):
    path='/World/Robots/'+side
    rot=(math.cos(yaw/2),0,0,math.sin(yaw/2))
    p=ref(s,path,model+'.usdc',(x,y,.765),rot)
    joint=P.FixedJoint(p.GetChild('root_joint'))
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(x,y,.765))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(*rot))

def build(folder, output, *, layout=None, models=('fr3', 'piper_x')):
    native = layout is not None
    d = layout if native else json.loads((folder/'layout.json').read_text())
    belt='Dynamic' in d
    gpu = 'Garment' in d or 'Fluid' in d or folder.name == 'play_stacking_toy'
    s=stage_for(output/'environment.usda')
    physics=P.Scene.Define(s,'/World/PhysicsScene')
    physics.CreateGravityDirectionAttr((0.,0.,-1.))
    physics.CreateGravityMagnitudeAttr(9.81)
    api=X.PhysxSceneAPI.Apply(physics.GetPrim())
    api.CreateEnableGPUDynamicsAttr().Set(gpu)
    api.CreateBroadphaseTypeAttr().Set('GPU' if gpu else 'MBP')
    physics.GetPrim().ApplyAPI('NewtonSceneAPI')
    physics.GetPrim().GetAttribute('newton:timeStepsPerSecond').Set(250)
    api.CreateTimeStepsPerSecondAttr().Set(250)
    r=d['Room']
    room_file = 'room.usd'
    if native and r['default'] not in ('Simple_Room', 'Simple_Room_nolight'):
        room_file = EXTRA / 'Room' / r['default'] / 'base0.usd'
    # Both orientation field names occur in the official evaluation groups.
    orientation = r['default_rot'] if 'default_rot' in r else r['default_ori']
    room=ref(s,'/World/Room',room_file,r['default_pos'],orientation,r['scale'])
    for mesh in Usd.PrimRange(room):
        if mesh.HasAPI(P.CollisionAPI):
            mesh.RemoveAPI(P.CollisionAPI)
    for i,(pos,size) in enumerate([((0,-1.66,1.05),(4.4,.06,2.1)),((0,2.40,1.05),(4.4,.06,2.1)),((-2.2,.37,1.05),(.06,4.1,2.1)),((2.2,.37,1.05),(.06,4.1,2.1))]):
        cube(s,'/World/Bounds/Wall'+str(i),pos,size).CreateVisibilityAttr('invisible')
    dome=UsdLux.DomeLight.Define(s,'/World/Sky')
    dome.CreateTextureFileAttr(Sdf.AssetPath('./assets/studio.hdr'))
    dome.CreateIntensityAttr(d['Background']['intensity'])
    floor_name = d['Ground']['materials']['default']
    floor = material_path(floor_name) if native and floor_name != 'material_0564' else 'floor.jpg'
    slab(s,'Ground',d['Ground']['default_pos'],(4.4,4.8,.1),floor,4.,1.)
    if not belt:
        table=d['Table']
        surface = material_path(table['default']) if native and table['default'] != 'material_0122' else 'table.png'
        slab(s,'Table',table['default_pos'],table['scale'],surface,1.,.8)
        tx, ty, _ = table['default_pos']
        width, depth, _ = table['scale']
        for i, (sx, sy) in enumerate([(-1,-1), (1,-1), (-1,1), (1,1)]):
            x = tx + sx * (width / 2 - .065)
            y = ty + sy * (depth / 2 - .07)
            cube(s, '/World/Mounts/Leg'+str(i), (x,y,.3825), (.06,.06,.665))
    for k in ['Dynamic','Rigid','Geometry','Garment']:
        for category, items in d.get(k, {}).items():
            for index, obj in enumerate(items):
                if obj.get('type') == 'cluttered':
                    obj = dict(obj, category=category, label=f'clutter_{category}_{index}')
                place(s, k, obj, native)
    add_special_objects(s, d, native=native)
    if folder.name == 'organize_table':
        # The native placement monitor requires fresh support impulses in
        # each action window, including for objects placed on earlier turns.
        for label in ('mouse', 'keyboard', 'garage', 'alarm'):
            item = s.GetPrimAtPath('/World/Rigid/' + label)
            X.PhysxRigidBodyAPI.Apply(item).CreateSleepThresholdAttr().Set(0.0)
    if folder.name in ('imitate_sorting_sequence', 'play_tic_tac_toe', 'make_kong'):
        cube(s,'/World/Mounts/Support',(0,.62,.74),(.32,.24,.05))
        robot(s,'fr3','Support',0.,.60,-math.pi/2)
    cam(s, 'Overview', *overview(folder.name), ap=(20.955, 11.787))
    if belt:
        cam(s,'Infeed',(-1.15,-.79,1.52),(-1.12,.10,.77),12)
    cam(s,'Top',(0,-.0801,1.995),(0,-.08,.765),15.5)
    s.GetRootLayer().Save()
    for model in models:
        entry=stage_for(output/(model+'.usda'))
        entry.GetRootLayer().subLayerPaths=['./environment.usda']
        if model=='fr3':
            robot(entry,model,'FR3',0,-.46 if not belt else -.47,math.pi/2)
            cam(entry,'Head',(.69,-.68,1.55),(0,-.05,.85),12.5)
            if 'photo' in d['Geometry']:
                cube(entry,'/World/Mounts/PhotoArm',(.115,-.375,1.016),(.25,.012,.016))
                cube(entry,'/World/Mounts/PhotoPost',(.232,-.375,.886),(.016,.016,.242))
        else:
            for side,x in [('Left',-.3),('Right',.3)]:robot(entry,model,side,x,-.45,math.pi/2)
            stand=d['Geometry']['camera_stand'][0]
            ref(entry,'/World/Geometry/camera_stand','camera_stand.usdc',stand['default_pos'],stand['default_ori'])
            cam(entry,'Head',(0,-.41,1.308),(0,-.41+.543/math.sqrt(3),.765),10.,(22.212,14.266))
        if entry.GetCompositionErrors():
            raise RuntimeError(entry.GetCompositionErrors())
        entry.GetRootLayer().Save()


def rebuild(folder):
    # Keep the usable stages intact if asset loading or cooking fails.
    with TemporaryDirectory(dir=folder, prefix='.build-') as temp:
        output = Path(temp)
        (output / 'assets').symlink_to(folder / 'assets', target_is_directory=True)
        build(folder, output)
        for name in ('environment', 'fr3', 'piper_x'):
            stage = output / (name + '.usda')
            stage.replace(folder / stage.name)
        print(f'Built {folder.name}: fr3, piper_x', flush=True)


if __name__ == "__main__":
    try:
        for n in requested:
            rebuild(ROOT / n)
    finally:
        app.close()
