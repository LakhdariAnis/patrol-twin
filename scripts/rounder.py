"""Rounder shapes from downloads with few triangles. Used by prepare_models.py, inside Blender.

rounder(): splits every face in four and moves the new points onto a smooth surface. For pipes, valves, wheels.
curved(): bends each triangle by the direction its corners look to ("PN triangles"). For the pump: its faces are so large that
rounder() would melt its edges and smear its rust.
"""
import math
from collections import defaultdict

import bmesh
import bpy
import numpy as np


def rounder(o, times=1, sharp=35):
    """times: how often each face is split in four. Edges sharper than `sharp` degrees stay sharp."""
    mesh = bmesh.new()
    mesh.from_mesh(o.data)
    size = max(max(v.co[i] for v in mesh.verts) - min(v.co[i] for v in mesh.verts) for i in range(3))
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=min(size * 1e-4, 1e-4))
    bmesh.ops.join_triangles(mesh, faces=mesh.faces, cmp_seam=False, cmp_sharp=False, cmp_uvs=True, cmp_vcols=False, cmp_materials=True,
                             angle_face_threshold=math.radians(12), angle_shape_threshold=math.radians(50))
    mesh.normal_update()
    crease = mesh.edges.layers.float.get('crease_edge') or mesh.edges.layers.float.new('crease_edge')
    for e in mesh.edges:
        e[crease] = 1.0 if len(e.link_faces) != 2 or e.calc_face_angle(0) > math.radians(sharp) else 0.0
    mesh.to_mesh(o.data)
    mesh.free()
    if 'custom_normal' in o.data.attributes:
        o.data.attributes.remove(o.data.attributes['custom_normal'])
    change = o.modifiers.new('round', 'SUBSURF')
    change.levels = change.render_levels = times
    change.uv_smooth, change.boundary_smooth, change.use_limit_surface = 'PRESERVE_BOUNDARIES', 'PRESERVE_CORNERS', False
    fine = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    o.modifiers.clear()
    fine.name = o.data.name
    o.data = fine
    fine.shade_smooth()
    fine.set_sharp_from_angle(angle=math.radians(sharp))


def curved(points, uvs, normals, sharp=50, parts=4):
    """points, normals: triangles x 3 corners x 3, uvs: triangles x 3 x 2. Each triangle becomes parts * parts smaller ones.
    The corners stay where they are. Edges over `sharp` degrees stay edges, but bend along their own line."""
    numbers = {}
    faces = np.array([[numbers.setdefault(tuple(np.round(p / 2e-5).astype(int)), len(numbers)) for p in t] for t in points])
    whole = np.array([len(set(f)) == 3 for f in faces])
    points, uvs, normals, faces = points[whole], uvs[whole], normals[whole], faces[whole]
    spots = np.zeros((len(numbers), 3))
    spots[faces.ravel()] = points.reshape(-1, 3)
    across = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    area = np.linalg.norm(across, axis=1)
    flat = across / np.maximum(area, 1e-15)[:, None]
    edges, around = defaultdict(list), defaultdict(set)
    for k, f in enumerate(faces):
        for a in range(3):
            edges[tuple(sorted((f[a], f[(a + 1) % 3])))].append(k)
            around[f[a]].add(k)
    smooth = {e for e, k in edges.items() if len(k) == 2 and flat[k[0]] @ flat[k[1]] > math.cos(math.radians(sharp))}

    # The direction of each corner: the average of the faces around it, as far as no sharp edge lies between them.
    corner = np.zeros((len(faces), 3, 3))
    for v, left in around.items():
        left = set(left)
        while left:
            group, todo = set(), [left.pop()]
            while todo:
                k = todo.pop()
                group.add(k)
                for w in faces[k]:
                    edge = tuple(sorted((v, w)))
                    if w != v and edge in smooth:
                        near = [m for m in edges[edge] if m in left]
                        left.difference_update(near)
                        todo += near
            way = sum(flat[k] * area[k] for k in group)
            for k in group:
                corner[k, list(faces[k]).index(v)] = way / max(np.linalg.norm(way), 1e-15)
    line = defaultdict(list)  # the sharp edges at each point
    for a, b in edges.keys() - smooth:
        line[a].append(b)
        line[b].append(a)

    def third(a, b, way, is_sharp):
        """The point at one third of the bent edge from a to b."""
        start, along = spots[a], spots[b] - spots[a]
        if not is_sharp:
            return (2 * start + spots[b] - (along @ way) * way) / 3
        if len(line[a]) == 2:  # the sharp line runs on through this point
            before = start - spots[line[a][0] if line[a][1] == b else line[a][1]]
            long, its = np.linalg.norm(along), np.linalg.norm(before)
            if before @ along > math.cos(math.radians(50)) * its * long and its > 0.4 * long:
                bent = before / its + along / long
                return start + bent / np.linalg.norm(bent) * long / 3
        return start + along / 3

    grid = [(i, j) for i in range(parts + 1) for j in range(parts + 1 - i)]
    at = {g: k for k, g in enumerate(grid)}
    small = [(at[i, j], at[i + 1, j], at[i, j + 1]) for i in range(parts) for j in range(parts - i)] \
        + [(at[i + 1, j], at[i + 1, j + 1], at[i, j + 1]) for i in range(parts) for j in range(parts - i - 1)]
    share = np.array([(1 - (i + j) / parts, i / parts, j / parts) for i, j in grid])
    u, v, w = share.T
    new_points, new_faces, new_uvs, new_normals = [], [], [], []
    for k, f in enumerate(faces):
        control = {}
        for a in range(3):
            b = (a + 1) % 3
            is_sharp = tuple(sorted((f[a], f[b]))) not in smooth
            control[a, b], control[b, a] = third(f[a], f[b], corner[k, a], is_sharp), third(f[b], f[a], corner[k, b], is_sharp)
        middle = sum(control.values()) / 6
        middle = middle + (middle - points[k].mean(axis=0)) / 2
        place = sum(np.outer(t ** 3, points[k, i]) for i, t in enumerate((u, v, w))) + 6 * np.outer(u * v * w, middle)
        for (a, b), p in control.items():
            place += 3 * np.outer(share[:, a] ** 2 * share[:, b], p)
        new_faces += [tuple(len(new_points) * len(grid) + i for i in t) for t in small]
        new_points.append(place)
        new_uvs.append(share @ uvs[k])
        way = share @ normals[k]
        new_normals.append(way / np.linalg.norm(way, axis=1, keepdims=True))
    return tuple(np.concatenate(a) for a in (new_points, new_uvs, new_normals)) + (new_faces,)


def curved_object(name, points, uvs, normals):
    points, uvs, normals, faces = curved(points, uvs, normals)
    data = bpy.data.meshes.new(name)
    data.from_pydata(points.tolist(), [], faces)
    corners = np.array(faces).ravel()
    data.uv_layers.new(name='UVMap').data.foreach_set('uv', uvs[corners].ravel().astype(np.float32))
    data.shade_smooth()
    data.normals_split_custom_set(normals[corners].tolist())
    o = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(o)
    return o
