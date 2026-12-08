#!/usr/bin/env python3
"""
Deterministic glTF 2.0 geometry generator for the canonical Cornell Box Showcase:
  - cornell_box_room.gltf    : 4m x 4m x 4m room (Red left wall, Green right wall, matte white floor/ceiling/back, emissive ceiling light)
  - cornell_box_blocks.gltf  : Tall rotated matte box (+17 deg) & short rotated matte box (-17 deg)
  - cornell_box_spheres.gltf : Mirror chrome metallic sphere & clearcoat glossy ceramic sphere

Materials use Khronos glTF 2.0 PBR (`baseColorFactor` in linear reflectance + `KHR_materials_emissive_strength` / `KHR_materials_clearcoat`).
"""

import base64
import json
import math
import os
import struct


def vec3_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec3_cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec3_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec3_norm(v):
    l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if l < 1e-8:
        return (0.0, 1.0, 0.0)
    return (v[0] / l, v[1] / l, v[2] / l)


def append_quad(positions, normals, uvs, indices, v0, v1, v2, v3, expected_n):
    c = vec3_cross(vec3_sub(v1, v0), vec3_sub(v2, v0))
    if vec3_dot(c, expected_n) < 0.0:
        v1, v3 = v3, v1
    base = len(positions)
    n = vec3_norm(expected_n)
    for v, uv in zip((v0, v1, v2, v3), ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
        positions.append(v)
        normals.append(n)
        uvs.append(uv)
    indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])


def append_oriented_box(positions, normals, uvs, indices, center, half_ext, yaw_deg):
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)

    def xform(lx, ly, lz):
        return (
            center[0] + lx * c + lz * s,
            center[1] + ly,
            center[2] - lx * s + lz * c,
        )

    def xform_n(nx, ny, nz):
        return vec3_norm((nx * c + nz * s, ny, -nx * s + nz * c))

    hx, hy, hz = half_ext
    faces = [
        ((-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz), (0, 1, 0)),     # +Y top
        ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), (0, -1, 0)), # -Y bottom
        ((hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (1, 0, 0)),     # +X
        ((-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-1, 0, 0)),# -X
        ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (0, 0, 1)),     # +Z
        ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (0, 0, -1)),# -Z
    ]
    for a, b, c_pt, d, n in faces:
        append_quad(
            positions, normals, uvs, indices,
            xform(*a), xform(*b), xform(*c_pt), xform(*d),
            xform_n(*n),
        )


def append_uv_sphere(positions, normals, uvs, indices, center, radius, slices=32, stacks=24):
    base = len(positions)
    for j in range(stacks + 1):
        v = j / stacks
        phi = v * math.pi
        sp, cp = math.sin(phi), math.cos(phi)
        for i in range(slices + 1):
            u = i / slices
            theta = u * 2.0 * math.pi
            st, ct = math.sin(theta), math.cos(theta)
            nx, ny, nz = sp * ct, cp, sp * st
            positions.append((center[0] + radius * nx, center[1] + radius * ny, center[2] + radius * nz))
            normals.append((nx, ny, nz))
            uvs.append((u, v))
    stride = slices + 1
    for j in range(stacks):
        for i in range(slices):
            a = base + j * stride + i
            b = base + j * stride + i + 1
            c = base + (j + 1) * stride + i + 1
            d = base + (j + 1) * stride + i
            # Outward winding check on first non-degenerate triangle
            va, vb, vd = positions[a], positions[b], positions[d]
            if j == 0:
                p0, p1, p2 = positions[b], positions[c], positions[d]
                n_avg = normals[c]
                if vec3_dot(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)), n_avg) < 0.0:
                    indices.extend([b, d, c])
                else:
                    indices.extend([b, c, d])
            elif j == stacks - 1:
                p0, p1, p2 = positions[a], positions[b], positions[d]
                n_avg = normals[a]
                if vec3_dot(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)), n_avg) < 0.0:
                    indices.extend([a, d, b])
                else:
                    indices.extend([a, b, d])
            else:
                p0, p1, p2 = positions[a], positions[b], positions[c]
                n_avg = normals[a]
                if vec3_dot(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)), n_avg) < 0.0:
                    indices.extend([a, c, b, a, d, c])
                else:
                    indices.extend([a, b, c, a, c, d])


def write_gltf(path, name, primitives, materials, extensions_used=None):
    bin_buf = bytearray()
    buffer_views = []
    accessors = []
    gltf_prims = []

    def pad4():
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)

    for prim in primitives:
        pos = prim["positions"]
        nrm = prim["normals"]
        uv = prim["uvs"]
        idx = prim["indices"]

        bmin = [min(p[k] for p in pos) for k in range(3)]
        bmax = [max(p[k] for p in pos) for k in range(3)]

        # POSITION
        pad4()
        p_off = len(bin_buf)
        for x, y, z in pos:
            bin_buf.extend(struct.pack("<fff", x, y, z))
        p_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": p_off, "byteLength": len(pos) * 12, "target": 34962})
        p_acc = len(accessors)
        accessors.append({"bufferView": p_bv, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": bmin, "max": bmax})

        # NORMAL
        pad4()
        n_off = len(bin_buf)
        for x, y, z in nrm:
            bin_buf.extend(struct.pack("<fff", x, y, z))
        n_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": n_off, "byteLength": len(nrm) * 12, "target": 34962})
        n_acc = len(accessors)
        accessors.append({"bufferView": n_bv, "componentType": 5126, "count": len(nrm), "type": "VEC3"})

        # TEXCOORD_0
        pad4()
        u_off = len(bin_buf)
        for s_uv, t_uv in uv:
            bin_buf.extend(struct.pack("<ff", s_uv, t_uv))
        u_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": u_off, "byteLength": len(uv) * 8, "target": 34962})
        u_acc = len(accessors)
        accessors.append({"bufferView": u_bv, "componentType": 5126, "count": len(uv), "type": "VEC2"})

        # INDICES (u32)
        pad4()
        i_off = len(bin_buf)
        for ii in idx:
            bin_buf.extend(struct.pack("<I", ii))
        i_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": i_off, "byteLength": len(idx) * 4, "target": 34963})
        i_acc = len(accessors)
        accessors.append({"bufferView": i_bv, "componentType": 5125, "count": len(idx), "type": "SCALAR"})

        gltf_prims.append({
            "attributes": {"POSITION": p_acc, "NORMAL": n_acc, "TEXCOORD_0": u_acc},
            "indices": i_acc,
            "material": prim["material"],
        })

    b64 = base64.b64encode(bytes(bin_buf)).decode("ascii")
    doc = {
        "asset": {"version": "2.0", "generator": "SplaX Cornell Box Generator"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": gltf_prims}],
        "materials": materials,
        "buffers": [{"byteLength": len(bin_buf), "uri": f"data:application/octet-stream;base64,{b64}"}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if extensions_used:
        doc["extensionsUsed"] = extensions_used

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"Wrote {path} ({len(bin_buf)} bytes BIN)")


def build_room(out_dir):
    prims = []
    # 0: Matte white walls (Floor + Ceiling + Back)
    p, n, u, idx = [], [], [], []
    # Floor Y=0 (+Y normal)
    append_quad(p, n, u, idx, (-2.0, 0.0, 2.0), (2.0, 0.0, 2.0), (2.0, 0.0, -2.0), (-2.0, 0.0, -2.0), (0.0, 1.0, 0.0))
    # Ceiling Y=4 (-Y normal)
    append_quad(p, n, u, idx, (-2.0, 4.0, 2.0), (-2.0, 4.0, -2.0), (2.0, 4.0, -2.0), (2.0, 4.0, 2.0), (0.0, -1.0, 0.0))
    # Back Wall Z=-2 (+Z normal)
    append_quad(p, n, u, idx, (-2.0, 0.0, -2.0), (2.0, 0.0, -2.0), (2.0, 4.0, -2.0), (-2.0, 4.0, -2.0), (0.0, 0.0, 1.0))
    prims.append({"positions": p, "normals": n, "uvs": u, "indices": idx, "material": 0})

    # 1: Left Red Wall X=-2 (+X normal)
    p, n, u, idx = [], [], [], []
    append_quad(p, n, u, idx, (-2.0, 0.0, 2.0), (-2.0, 0.0, -2.0), (-2.0, 4.0, -2.0), (-2.0, 4.0, 2.0), (1.0, 0.0, 0.0))
    prims.append({"positions": p, "normals": n, "uvs": u, "indices": idx, "material": 1})

    # 2: Right Green Wall X=+2 (-X normal)
    p, n, u, idx = [], [], [], []
    append_quad(p, n, u, idx, (2.0, 0.0, -2.0), (2.0, 0.0, 2.0), (2.0, 4.0, 2.0), (2.0, 4.0, -2.0), (-1.0, 0.0, 0.0))
    prims.append({"positions": p, "normals": n, "uvs": u, "indices": idx, "material": 2})

    # 3: Emissive Ceiling Light Panel Y=3.97 (-Y normal)
    p, n, u, idx = [], [], [], []
    append_quad(p, n, u, idx, (-0.48, 3.97, 0.32), (-0.48, 3.97, -0.44), (0.48, 3.97, -0.44), (0.48, 3.97, 0.32), (0.0, -1.0, 0.0))
    prims.append({"positions": p, "normals": n, "uvs": u, "indices": idx, "material": 3})

    materials = [
        {"name": "CornellWhite", "pbrMetallicRoughness": {"baseColorFactor": [0.73, 0.73, 0.73, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92}},
        {"name": "CornellRed", "pbrMetallicRoughness": {"baseColorFactor": [0.63, 0.065, 0.05, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92}},
        {"name": "CornellGreen", "pbrMetallicRoughness": {"baseColorFactor": [0.12, 0.45, 0.15, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.92}},
        {
            "name": "CornellCeilingLight",
            "pbrMetallicRoughness": {"baseColorFactor": [1.0, 0.95, 0.85, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.5},
            "emissiveFactor": [1.0, 0.90, 0.72],
            "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 6.0}},
        },
    ]
    write_gltf(os.path.join(out_dir, "cornell_box_room.gltf"), "CornellBoxRoom", prims, materials, ["KHR_materials_emissive_strength"])


def build_blocks(out_dir):
    p, n, u, idx = [], [], [], []
    # Canonical Tall Box (rotated +17 deg, back-left) & Short Box (rotated -17 deg, front-right)
    append_oriented_box(p, n, u, idx, (-0.66, 1.20, -0.58), (0.59, 1.20, 0.59), 17.0)
    append_oriented_box(p, n, u, idx, (0.62, 0.60, 0.44), (0.59, 0.60, 0.59), -17.0)
    materials = [
        {"name": "CornellBoxMatteWhite", "pbrMetallicRoughness": {"baseColorFactor": [0.73, 0.73, 0.73, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.90}},
    ]
    write_gltf(os.path.join(out_dir, "cornell_box_blocks.gltf"), "CornellBoxBlocks", [{"positions": p, "normals": n, "uvs": u, "indices": idx, "material": 0}], materials)


def build_spheres(out_dir):
    prims = []
    # Sphere 0: Mirror Chrome Sphere (back-left)
    p0, n0, u0, idx0 = [], [], [], []
    append_uv_sphere(p0, n0, u0, idx0, (-0.72, 0.62, -0.52), 0.62)
    prims.append({"positions": p0, "normals": n0, "uvs": u0, "indices": idx0, "material": 0})

    # Sphere 1: Glossy Clearcoat Ceramic Sphere (front-right)
    p1, n1, u1, idx1 = [], [], [], []
    append_uv_sphere(p1, n1, u1, idx1, (0.66, 0.56, 0.48), 0.56)
    prims.append({"positions": p1, "normals": n1, "uvs": u1, "indices": idx1, "material": 1})

    materials = [
        {"name": "MirrorChrome", "pbrMetallicRoughness": {"baseColorFactor": [0.95, 0.95, 0.97, 1.0], "metallicFactor": 1.0, "roughnessFactor": 0.06}},
        {
            "name": "ClearcoatCeramic",
            "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.85, 0.88, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.18},
            "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.08}},
        },
    ]
    write_gltf(os.path.join(out_dir, "cornell_box_spheres.gltf"), "CornellBoxSpheres", prims, materials, ["KHR_materials_clearcoat"])


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out = os.path.normpath(os.path.join(script_dir, "..", "assets", "cornell_box", "raw"))
    build_room(out)
    build_blocks(out)
    build_spheres(out)
