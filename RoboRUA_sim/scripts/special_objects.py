"""Articulated props and PhysX particle fluids in the RoboDojo seed layouts."""

from pathlib import Path

import numpy as np
from omni.physx.scripts import particleUtils
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import Delaunay
from seed_layout import object_path


# Relative link masses measured after PhysX cooked each source USDZ. Scaling
# these weights preserves the mass distribution when applying the layout mass.
LINK_WEIGHTS = {
    ("toaster", 0): {"base": .221137, "link_0": .008168, "link_1": .004369, "link_2": .000143},
    ("toaster", 1): {"base": .349283, "link_0": .00125631, "link_1": .00396761},
    ("toaster", 2): {"base": .208962, "link_0": .00826037, "link_1": .5, "link_2": .00008651,
                     "link_3": .00008651, "link_4": .00008209},
    ("toaster", 4): {"base": .163425, "link_0": .5, "link_1": .00185163, "link_2": .00175653},
    ("laptop", 0): {"E_body_1": .249902, "E_displayer_5": .244225},
    ("egg_holder", 0): {"E_lid_25": .033697, "E_body_5": .069651},
    ("SpringButton", 2): {"E_body_16": .004194, "E_button_01_13": .015693},
    ("SpringButton", 3): {"E_body_16": .004194, "E_button_01_13": .014490},
}

LIQUID_COLORS = {
    "Linen_Blue": (.035, .25, .80),
    "Linen_Yellow": (.95, .63, .045),
    "Linen_Red": (.83, .042, .035),
}


def _reference(stage, kind, obj, native):
    path = f"/World/{kind}/{obj['label']}"
    if native:
        file = str(object_path(kind, obj['category'], obj['category_idx']))
    else:
        file = f"./assets/{obj['category']}_{obj['category_idx']:05d}/object.usdz"
    root = UsdGeom.Xform.Define(stage, path)
    root.GetPrim().GetReferences().AddReference(file)
    if not root.GetPrim().GetChildren():
        raise RuntimeError(f"Could not load {file} at {path}")
    root.ClearXformOpOrder()
    root.AddTranslateOp(opSuffix="layout").Set(Gf.Vec3d(*obj["default_pos"]))
    root.AddOrientOp(opSuffix="layout").Set(Gf.Quatf(*obj["default_ori"]).GetNormalized())
    root.AddScaleOp(opSuffix="layout").Set(Gf.Vec3f(*obj["scale"]))
    return root


def _articulation(stage, obj, native):
    root = _reference(stage, "Articulation", obj, native)
    # The four laptop variants share the same link geometry and inertia.
    model = 0 if obj["category"] == "laptop" else obj["category_idx"]
    weights = LINK_WEIGHTS[obj["category"], model]
    mass_scale = obj["physics"]["mass"] / sum(weights.values())
    needs_anchor = obj["physics"].get("fixed_base", True)
    if obj["category"] == "laptop":
        # The layout locates the base link. The laptop's USD container origin
        # is 77 mm behind it, which would leave the keyboard off the stand.
        base = UsdGeom.Xformable(root.GetPrim().GetChild("E_body_1"))
        offset = base.GetLocalTransformation().ExtractTranslation()
        root.AddTranslateOp(opSuffix="baseOrigin").Set(-offset)
    transform = root.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    for prim in Usd.PrimRange(root.GetPrim()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            mass = weights[prim.GetName()] * mass_scale
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr().Set(mass)
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.)
        if prim.IsA(UsdPhysics.FixedJoint):
            joint = UsdPhysics.FixedJoint(prim)
            if joint.GetBody0Rel().GetTargets():
                continue
            # The toaster exports two world anchors. Keep one, in the new
            # world frame. The egg carton explicitly requests a free base.
            if not needs_anchor:
                prim.SetActive(False)
                continue
            position = transform.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
            rotation = Gf.Quatf(transform.ExtractRotationQuat()) * joint.GetLocalRot0Attr().Get()
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(position))
            joint.CreateLocalRot0Attr().Set(rotation.GetNormalized())
            needs_anchor = False
        if obj["category"] == "egg_holder" and prim.IsA(UsdPhysics.RevoluteJoint):
            # Damp the initial contact impulse so the lid stays open until pushed.
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr().Set("acceleration")
            drive.CreateDampingAttr().Set(10.)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            contact.CreateRestOffsetAttr().Set(0.)
            contact.CreateContactOffsetAttr().Set(.0005)
            if prim.GetAttribute("physics:approximation").Get() == "sdf":
                # CPU scenes need solid convex contacts on the touchpad and toaster.
                UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Set("convexDecomposition")


def _particle_positions(mesh, spacing, scale):
    vertices = np.asarray(mesh.GetPointsAttr().Get()) * scale
    axes = [np.arange(lo, hi + spacing * .01, spacing)
            for lo, hi in zip(vertices.min(axis=0), vertices.max(axis=0))]
    samples = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    inside = Delaunay(vertices).find_simplex(samples, tol=1e-6) >= 0
    return Vt.Vec3fArray.FromNumpy(samples[inside].astype(np.float32))


def _fluid(stage, obj, native):
    root = _reference(stage, "Fluid", obj, native)
    # Keep the seed volume below the shoulder of the bottle. The source
    # layout's larger volume intersects the tapered neck, ejecting droplets
    # on the very first step. Only the initial seed moves with this correction.
    bottle = stage.GetPrimAtPath("/World/Rigid/" + obj["relative_plane"])
    if bottle:
        center = UsdGeom.Xformable(bottle).ComputeLocalToWorldTransform(0).ExtractTranslation()
        position = root.GetPrim().GetAttribute("xformOp:translate:layout")
        if position.Get()[2] > center[2]:
            position.Set(center)
    settings = obj["physics"]["particle_system"]
    material_settings = obj["physics"]["particle_material"]
    radius = settings["fluid_rest_offset"]
    mesh = UsdGeom.Mesh(root.GetPrim().GetChild("model"))
    positions = _particle_positions(mesh, 2 * radius, obj["visual"]["scale"])
    mesh.GetPrim().SetActive(False)

    # Separate systems keep the three liquid colours distinct during pouring.
    system_path = Sdf.Path("/World/ParticleSystems").AppendChild(obj["label"])
    system = particleUtils.add_physx_particle_system(
        stage, system_path, simulation_owner=Sdf.Path("/World/PhysicsScene"),
        enable_ccd=True, max_velocity=settings["max_velocity"],
        contact_offset=settings["contact_offset"], rest_offset=settings["rest_offset"],
        particle_contact_offset=settings["particle_contact_offset"],
        solid_rest_offset=settings["solid_rest_offset"], fluid_rest_offset=radius,
    )
    particleUtils.add_physx_particle_isosurface(
        stage, system_path, enabled=True, grid_spacing=radius, surface_distance=1.6 * radius
    )
    density = material_settings.get("density") or 1000.
    particles_path = root.GetPath().AppendChild("particles")
    particleUtils.add_physx_particleset_pointinstancer(
        stage, particles_path, positions, Vt.Vec3fArray(len(positions)), system_path,
        self_collision=True, fluid=True, particle_group=0,
        particle_mass=density * (2 * radius) ** 3, density=0.,
    )
    sphere = UsdGeom.Sphere.Get(stage, particles_path.AppendChild("particlePrototype0"))
    sphere.CreateRadiusAttr().Set(radius)

    color = LIQUID_COLORS[Path(obj["visual"]["visual_mdl_path"]).stem]
    material = UsdShade.Material.Define(stage, "/World/Looks/Liquid_" + obj["label"])
    shader = UsdShade.Shader.Define(stage, material.GetPath().AppendChild("Surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.16)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    params = {k: v for k, v in material_settings.items() if v is not None}
    particleUtils.add_pbd_particle_material(stage, material.GetPath(), **params)
    binding = UsdShade.MaterialBindingAPI.Apply(system.GetPrim())
    binding.Bind(material)
    binding.Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    UsdShade.MaterialBindingAPI.Apply(sphere.GetPrim()).Bind(material)


def add_special_objects(stage, layout, *, native=False):
    for items in layout.get("Articulation", {}).values():
        for obj in items:
            _articulation(stage, obj, native)
    for items in layout.get("Fluid", {}).values():
        for obj in items:
            _fluid(stage, obj, native)
