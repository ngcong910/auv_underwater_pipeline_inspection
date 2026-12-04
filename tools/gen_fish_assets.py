#!/usr/bin/env python3
"""
Procedural 5-species marine life generator for Stage 4 (Boids + Physical Collisions).
Generates LOD0/LOD1 Wavefront OBJ meshes + albedo/normal PNG textures (RGB, 3-channel)
and writes `scenarios/network_fish.scn` + `scenarios/network_fish_looks.scn`
with >= 264 `<animated>` entities using `<trajectory type="manual">`.

Species roster (total default = 264 fish):
  1. anchovy   (140x, L=0.10 m, m=0.035 kg): dense shimmering silver schools, phototaxis to spotlights
  2. snapper   (56x,  L=0.33 m, m=0.650 kg): striped pods of 7-10 cruising around pipes
  3. grouper   (4x,   L=1.25 m, m=15.00 kg): solitary heavy reef predators, curious & aggressive ramming
  4. flounder  (34x,  L=0.36 m, m=0.800 kg): flat benthic fish resting on heightmap, startle upward
  5. jellyfish (30x,  L=0.28 m, m=0.500 kg): translucent bell drifting passively with ocean currents
"""

import argparse
import json
import math
import pathlib
import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "simulation" / "mbari_vehicles_sim" / "stonefish_ws" / "src" / "MOLA_AUV" / "mola_auv_sim"
SCENARIOS_DIR = PKG_DIR / "scenarios"
DATA_DIR = PKG_DIR / "data"
FISH_V2_MESH = DATA_DIR / "fish_v2" / "mesh"
FISH_V2_TEX = DATA_DIR / "fish_v2" / "texture"
CONFIG_DIR = ROOT / "config"


def build_fusiform_fish_obj(length: float, width: float, height: float, flat_benthic: bool,
                            n_seg: int, n_ring: int) -> str:
    """Create streamlined fusiform or flat-benthic fish mesh oriented along +X (nose at +L/2)."""
    verts = []
    uvs = []
    faces = []

    xs = np.linspace(-0.5 * length, 0.5 * length, n_seg)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False)

    for i, x in enumerate(xs):
        t = (x + 0.5 * length) / length  # 0=tail, 1=nose
        # Hydrodynamic NACA-like foil + flared caudal fin near tail (t < 0.16)
        if t < 0.16:
            # Narrow peduncle expanding into vertical caudal fin
            w_scale = 0.16 + 0.15 * (0.16 - t) / 0.16
            h_scale = 0.25 + 0.72 * ((0.16 - t) / 0.16) ** 0.85
        else:
            u = (t - 0.16) / 0.84
            # Bulges maximally around u=0.62 (anterior torso)
            env = math.sin(math.pi * (1.0 - 0.85 * u ** 1.35)) ** 0.75
            w_scale = max(0.08, env)
            h_scale = max(0.10, env)
        if flat_benthic:
            # Flounder: wide flat horizontal body (width large, height low)
            w_scale *= 1.65
            h_scale *= 0.36

        ry = 0.5 * width * w_scale
        rz = 0.5 * height * h_scale
        for j, th in enumerate(thetas):
            vy = ry * math.cos(th)
            vz = rz * math.sin(th)
            verts.append((float(x), float(vy), float(vz)))
            uvs.append((float(t), float(j) / float(n_ring)))

    # Tail & nose caps
    verts.append((-0.52 * length, 0.0, 0.0))
    uvs.append((0.0, 0.5))
    tail_idx = len(verts)
    verts.append((0.52 * length, 0.0, 0.0))
    uvs.append((1.0, 0.5))
    nose_idx = len(verts)

    for i in range(n_seg - 1):
        row0 = i * n_ring + 1
        row1 = (i + 1) * n_ring + 1
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            a = row0 + j
            b = row0 + jn
            c = row1 + jn
            d = row1 + j
            faces.append((a, b, c))
            faces.append((a, c, d))

    # End caps
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        faces.append((tail_idx, 1 + jn, 1 + j))
        last0 = (n_seg - 1) * n_ring + 1
        faces.append((nose_idx, last0 + j, last0 + jn))

    # Add dorsal fin finlets for non-flat detailed LOD0
    if not flat_benthic and n_seg >= 10:
        f_base = len(verts) + 1
        dorsal = [
            (-0.12 * length, 0.0, -0.45 * height),
            (-0.26 * length, 0.0, -0.92 * height),
            (0.05 * length, 0.0, -0.82 * height),
            (0.18 * length, 0.0, -0.46 * height),
        ]
        for vx, vy, vz in dorsal:
            verts.append((float(vx), float(vy), float(vz)))
            uvs.append((0.5, 0.1))
        faces.append((f_base, f_base + 1, f_base + 2))
        faces.append((f_base, f_base + 2, f_base + 3))
        faces.append((f_base, f_base + 2, f_base + 1))
        faces.append((f_base, f_base + 3, f_base + 2))

    lines = ["# Procedural Fish Mesh (MOLA Stage 4)\n"]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
    for u, v in uvs:
        lines.append(f"vt {u:.4f} {v:.4f}\n")
    for a, b, c in faces:
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return "".join(lines)


def build_jellyfish_obj(diam: float, height: float, n_seg: int, n_ring: int) -> str:
    """Create bell dome + tentacle skirt along Z axis (dome top at -Z/2 in NED)."""
    verts = []
    uvs = []
    faces = []
    rad = 0.5 * diam

    # Bell rings from apex to rim
    for i in range(n_seg):
        u = i / float(n_seg - 1)
        phi = u * 0.58 * math.pi
        r = rad * math.sin(phi)
        z = -0.35 * height * math.cos(phi)
        for j in range(n_ring):
            th = 2.0 * math.pi * j / float(n_ring)
            verts.append((r * math.cos(th), r * math.sin(th), z))
            uvs.append((u, j / float(n_ring)))

    # Outer skirt / trailing tentacles
    for k in range(3):
        frac = (k + 1) / 3.0
        r = rad * (0.85 - 0.35 * frac)
        z = 0.10 * height + frac * 0.65 * height
        for j in range(n_ring):
            th = 2.0 * math.pi * j / float(n_ring)
            wave = 1.0 + 0.18 * math.sin(4.0 * th + k)
            verts.append((r * wave * math.cos(th), r * wave * math.sin(th), z))
            uvs.append((0.75 + 0.08 * k, j / float(n_ring)))

    total_rings = n_seg + 3
    for i in range(total_rings - 1):
        row0 = i * n_ring + 1
        row1 = (i + 1) * n_ring + 1
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            faces.append((row0 + j, row0 + jn, row1 + jn))
            faces.append((row0 + j, row1 + jn, row1 + j))

    lines = ["# Procedural Jellyfish Mesh (MOLA Stage 4)\n"]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
    for u, v in uvs:
        lines.append(f"vt {u:.4f} {v:.4f}\n")
    for a, b, c in faces:
        lines.append(f"f {a}/{a} {b}/{b} {c}/{c}\n")
    return "".join(lines)


def build_capsule_proxy_obj(length: float, radius: float, segs: int = 10, rings: int = 6) -> str:
    """Convex-friendly physical bounding mesh along X for Bullet collision."""
    verts = []
    faces = []
    half_body = max(0.02, 0.5 * length - radius)
    # Minimal 8-ring low-poly capsule prism for Bullet convex hull (ultra fast!)
    xs = np.linspace(-0.5 * length, 0.5 * length, rings)
    for i, x in enumerate(xs):
        ax = max(0.0, abs(x) - half_body)
        r = radius * math.sqrt(max(0.04, 1.0 - min(0.95, (ax / max(1e-4, radius)) ** 2)))
        for j in range(segs):
            th = 2.0 * math.pi * j / float(segs)
            verts.append((float(x), float(r * math.cos(th)), float(r * math.sin(th))))
    verts.append((-0.5 * length, 0.0, 0.0))
    t_idx = len(verts)
    verts.append((0.5 * length, 0.0, 0.0))
    n_idx = len(verts)

    for i in range(rings - 1):
        r0 = i * segs + 1
        r1 = (i + 1) * segs + 1
        for j in range(segs):
            jn = (j + 1) % segs
            faces.append((r0 + j, r0 + jn, r1 + jn))
            faces.append((r0 + j, r1 + jn, r1 + j))
    for j in range(segs):
        jn = (j + 1) % segs
        faces.append((t_idx, 1 + jn, 1 + j))
        last0 = (rings - 1) * segs + 1
        faces.append((n_idx, last0 + j, last0 + jn))

    lines = ["# Low-poly Bullet Collision Proxy (MOLA Stage 4)\n"]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
    for a, b, c in faces:
        lines.append(f"f {a} {b} {c}\n")
    return "".join(lines)


def make_species_texture(species: str, size: int = 256) -> Image.Image:
    """Procedural RGB (3-channel) scales/skin texture for a marine species."""
    rng = np.random.default_rng(abs(hash(species)) % (2**31))
    u = np.linspace(0, 1, size)[None, :]  # u=0 tail, u=1 head
    v = np.linspace(0, 1, size)[:, None]  # v=0.5 dorsal/ventral wrap
    scales = 0.5 + 0.5 * np.sin(u * 65.0) * np.sin(v * 48.0)

    if species == "anchovy":
        base = np.zeros((size, size, 3), dtype=np.float32)
        dorsal = np.exp(-((v - 0.75) ** 2) / 0.08)
        base[:, :, 0] = 175 + 45 * scales - 60 * dorsal
        base[:, :, 1] = 195 + 40 * scales - 35 * dorsal
        base[:, :, 2] = 215 + 30 * scales
    elif species == "snapper":
        stripes = 0.5 + 0.5 * np.sin(u * 26.0)
        base = np.zeros((size, size, 3), dtype=np.float32)
        base[:, :, 0] = 185 - 75 * stripes + 20 * scales
        base[:, :, 1] = 155 - 50 * stripes + 25 * scales
        base[:, :, 2] = 95 + 35 * (1.0 - stripes)
    elif species == "grouper":
        mottle = rng.normal(0.0, 18.0, (size // 8, size // 8))
        mottle = np.array(Image.fromarray(mottle).resize((size, size), Image.Resampling.BILINEAR))
        base = np.zeros((size, size, 3), dtype=np.float32)
        base[:, :, 0] = 96 + mottle + 14 * scales
        base[:, :, 1] = 84 + mottle + 12 * scales
        base[:, :, 2] = 62 + 0.8 * mottle
    elif species == "flounder":
        spots = rng.normal(0.0, 26.0, (size // 6, size // 6))
        spots = np.array(Image.fromarray(spots).resize((size, size), Image.Resampling.BILINEAR))
        base = np.zeros((size, size, 3), dtype=np.float32)
        base[:, :, 0] = 152 + spots + 12 * scales
        base[:, :, 1] = 136 + spots + 10 * scales
        base[:, :, 2] = 104 + 0.8 * spots
    else:  # jellyfish
        pulse = 0.5 + 0.5 * np.sin(v * 24.0 + u * 8.0)
        base = np.zeros((size, size, 3), dtype=np.float32)
        base[:, :, 0] = 195 + 45 * pulse
        base[:, :, 1] = 205 + 40 * pulse
        base[:, :, 2] = 240 + 15 * (1.0 - u)

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    # Paint dark eye near head (u ~ 0.88)
    if species != "jellyfish":
        dr = ImageDraw.Draw(img)
        for vy in (int(size * 0.28), int(size * 0.72)):
            ex, ey = int(size * 0.88), vy
            dr.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], fill=(20, 22, 24))
            dr.ellipse([ex - 3, ey - 3, ex + 2, ey + 2], fill=(220, 230, 240))
    return img


def generate_fish_scene(total_count: int = 264, seed: int = 42, include_bubbles: bool = True) -> dict:
    FISH_V2_MESH.mkdir(parents=True, exist_ok=True)
    FISH_V2_TEX.mkdir(parents=True, exist_ok=True)

    gt_net = json.loads((CONFIG_DIR / "network_ground_truth.json").read_text(encoding="utf-8"))
    # Gather centerline sample anchors across main, branch_t, branch_y
    anchors = []
    for pid, pinfo in gt_net["pipes"].items():
        for seg in pinfo["segments"]:
            p0 = seg["p_start"]
            p1 = seg["p_end"]
            mid = [0.5 * (p0[j] + p1[j]) for j in range(3)]
            anchors.append((pid, p0, float(seg["yaw_rad"])))
            anchors.append((pid, mid, float(seg["yaw_rad"])))

    # Scale species distribution proportionally if --fish <N> differs from 264
    scale_n = max(1, total_count) / 264.0
    n_grouper = max(2, int(round(4 * scale_n))) if total_count >= 20 else 1
    n_jelly = max(2, int(round(30 * scale_n)))
    n_flounder = max(2, int(round(34 * scale_n)))
    n_snapper = max(4, int(round(56 * scale_n)))
    n_anchovy = max(1, total_count - (n_grouper + n_jelly + n_flounder + n_snapper))

    species_specs = {
        "anchovy":   {"count": n_anchovy,  "len": 0.11, "wid": 0.025, "hei": 0.032, "mass": 0.035, "flat": False, "jelly": False},
        "snapper":   {"count": n_snapper,  "len": 0.34, "wid": 0.075, "hei": 0.115, "mass": 0.650, "flat": False, "jelly": False},
        "grouper":   {"count": n_grouper,  "len": 1.25, "wid": 0.340, "hei": 0.420, "mass": 15.00, "flat": False, "jelly": False},
        "flounder":  {"count": n_flounder, "len": 0.36, "wid": 0.180, "hei": 0.060, "mass": 0.800, "flat": True,  "jelly": False},
        "jellyfish": {"count": n_jelly,    "len": 0.28, "wid": 0.280, "hei": 0.340, "mass": 0.500, "flat": False, "jelly": True},
    }

    # Write meshes & textures + looks XML
    looks_lines = ['<?xml version="1.0"?>\n<scenario>\n    <looks>\n']
    # Neutral flat fish normal map
    nrm_img = Image.new("RGB", (64, 64), (128, 128, 255))
    nrm_path = FISH_V2_TEX / "fish_v2_normal.png"
    nrm_img.save(nrm_path)

    for sp, sp_cfg in species_specs.items():
        if sp_cfg["jelly"]:
            lod0 = build_jellyfish_obj(sp_cfg["wid"], sp_cfg["hei"], 8, 12)
            lod1 = build_jellyfish_obj(sp_cfg["wid"], sp_cfg["hei"], 5, 8)
            phy = build_capsule_proxy_obj(sp_cfg["wid"], 0.48 * sp_cfg["wid"], segs=8, rings=4)
        else:
            lod0 = build_fusiform_fish_obj(sp_cfg["len"], sp_cfg["wid"], sp_cfg["hei"], sp_cfg["flat"], 12, 10)
            lod1 = build_fusiform_fish_obj(sp_cfg["len"], sp_cfg["wid"], sp_cfg["hei"], sp_cfg["flat"], 7, 6)
            phy = build_capsule_proxy_obj(sp_cfg["len"], 0.45 * max(sp_cfg["wid"], sp_cfg["hei"]), segs=8, rings=4)
        (FISH_V2_MESH / f"{sp}_lod0.obj").write_text(lod0, encoding="utf-8")
        (FISH_V2_MESH / f"{sp}_lod1.obj").write_text(lod1, encoding="utf-8")
        (FISH_V2_MESH / f"{sp}_phy.obj").write_text(phy, encoding="utf-8")
        make_species_texture(sp).save(FISH_V2_TEX / f"{sp}_albedo.png")

        rough = "0.22" if sp == "jellyfish" else "0.35"
        metal = "0.35" if sp == "anchovy" else "0.08"
        looks_lines.append(
            f'        <look name="look_fish_{sp}" gray="1.0" roughness="{rough}" metalness="{metal}" '
            f'texture="fish_v2/texture/{sp}_albedo.png" normal_map="fish_v2/texture/fish_v2_normal.png"/>\n'
        )
    looks_lines.append("    </looks>\n</scenario>\n")
    (SCENARIOS_DIR / "network_fish_looks.scn").write_text("".join(looks_lines), encoding="utf-8")

    # Populate animated entities (<trajectory type="manual"> with deterministic initial spawns)
    rng = np.random.default_rng(seed + 404)
    scn_lines = ['<?xml version="1.0"?>\n<scenario>\n']

    # Preserve rising gas bubble plumes around leaks
    if include_bubbles:
        m_segs = gt_net["pipes"]["main"]["segments"]
        bt_segs = gt_net["pipes"]["branch_t"]["segments"]
        by_segs = gt_net["pipes"]["branch_y"]["segments"]
        leak_coords = [
            m_segs[min(6, len(m_segs) - 1)]["p_start"],
            m_segs[min(22, len(m_segs) - 1)]["p_start"],
            bt_segs[len(bt_segs) // 2]["p_start"],
            by_segs[len(by_segs) // 2]["p_start"],
        ]
        for li, (lx, ly, lz) in enumerate(leak_coords):
            for bi in range(2):
                kps = []
                for k in range(7):
                    f = k / 6.0
                    kps.append(
                        f'            <keypoint time="{f * 4.5:.2f}" '
                        f'xyz="{lx + 0.08*math.sin(k):.3f} {ly + 0.08*math.cos(k):.3f} {lz - 0.25 - 4.0*f:.3f}" rpy="0 0 {k:.2f}"/>\n'
                    )
                scn_lines.append(
                    f"""    <animated name="NetBubble_{li}_{bi:02d}" type="model" collisions="false">
        <physical><mesh filename="fish/mesh/proxy_box.obj" scale="0.2"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="network/mesh/bubble_plume.obj" scale="0.8"/><origin xyz="0 0 {bi * 0.6:.2f}" rpy="0 0 0"/></visual>
        <material name="Neutral"/><look name="gas_bubble"/>
        <trajectory type="pwl" playback="repeat">
{''.join(kps)}        </trajectory>
    </animated>\n"""
                )

    roster_meta = []
    # Spawn 264 fish across the network, with a high concentration in the first 35 m so cameras & AUV interact immediately
    idx_global = 0
    for sp, sp_cfg in species_specs.items():
        for k in range(sp_cfg["count"]):
            idx_global += 1
            if k % 3 == 0:
                # Near AUV start (main s=3..28 m)
                anc_idx = int(rng.integers(2, min(30, len(anchors))))
            else:
                anc_idx = int(rng.integers(0, len(anchors)))
            pid, xyz, yaw0 = anchors[anc_idx]
            lat_off = float(rng.uniform(-5.5, 5.5))
            ax = float(xyz[0]) + float(rng.uniform(-2.0, 2.0)) - lat_off * math.sin(yaw0)
            ay = float(xyz[1]) + float(rng.uniform(-2.0, 2.0)) + lat_off * math.cos(yaw0)
            if sp == "flounder":
                az = float(xyz[2]) + 0.22  # resting near seabed
            elif sp == "jellyfish":
                az = float(xyz[2]) - float(rng.uniform(1.2, 3.2))
            else:
                az = float(xyz[2]) - float(rng.uniform(0.5, 2.8))
            psi = float(rng.uniform(-math.pi, math.pi))

            # Use LOD1 for numerous small schooling fish to keep high GPU FPS; LOD0 for larger/closer species
            vmesh = f"fish_v2/mesh/{sp}_lod1.obj" if (sp == "anchovy" and k % 3 != 0) else f"fish_v2/mesh/{sp}_lod0.obj"
            pmesh = f"fish_v2/mesh/{sp}_phy.obj"
            ename = f"NetFish_{sp}_{k:03d}"

            scn_lines.append(
                f"""    <animated name="{ename}" type="model" collisions="true">
        <physical><mesh filename="{pmesh}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></physical>
        <visual><mesh filename="{vmesh}" scale="1.0"/><origin xyz="0 0 0" rpy="0 0 0"/></visual>
        <material name="Neutral"/><look name="look_fish_{sp}"/>
        <trajectory type="manual">
            <keypoint time="0.0" xyz="{ax:.3f} {ay:.3f} {az:.3f}" rpy="0.0 0.0 {psi:.4f}"/>
        </trajectory>
    </animated>\n"""
            )
            roster_meta.append({
                "name": ename,
                "species": sp,
                "mass_kg": sp_cfg["mass"],
                "length_m": sp_cfg["len"],
                "radius_m": round(0.5 * max(sp_cfg["wid"], sp_cfg["hei"]), 4),
                "init_xyz": [round(ax, 3), round(ay, 3), round(az, 3)],
                "init_yaw": round(psi, 4),
            })

    scn_lines.append("</scenario>\n")
    (SCENARIOS_DIR / "network_fish.scn").write_text("".join(scn_lines), encoding="utf-8")

    # Ensure pipeline_network.scn includes network_fish_looks.scn
    master_p = SCENARIOS_DIR / "pipeline_network.scn"
    if master_p.exists():
        mtxt = master_p.read_text(encoding="utf-8")
        inc = '<include file="$(find mola_auv_sim)/scenarios/network_fish_looks.scn"/>'
        if inc not in mtxt:
            mtxt = mtxt.replace(
                '<include file="$(find mola_auv_sim)/scenarios/network_looks.scn"/>',
                '<include file="$(find mola_auv_sim)/scenarios/network_looks.scn"/>\n    ' + inc,
            )
            master_p.write_text(mtxt, encoding="utf-8")

    summary = {sp: cfg["count"] for sp, cfg in species_specs.items()}
    summary["total"] = len(roster_meta)
    (CONFIG_DIR / "fish_roster.json").write_text(
        json.dumps({"seed": seed, "counts": summary, "fish": roster_meta}, indent=2), encoding="utf-8"
    )
    print(f"[FISH] Generated {len(roster_meta)} manual-trajectory fish across 5 species: {summary}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Generate procedural 5-species marine fish & network_fish.scn (Stage 4)")
    ap.add_argument("--count", type=int, default=264, help="Total fish count (default: 264 >= 250)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generate_fish_scene(args.count, args.seed)


if __name__ == "__main__":
    main()
