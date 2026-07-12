use glam::{
    Mat4, Vec3,
    camera::rh::{proj::directx, view},
};

use crate::{MeshGroup, SceneMesh, Vertex3d, frustum_planes, merge_meshes, sphere_in_frustum};

/// A right-handed perspective view_proj looking down -Z from the origin, matching
/// how `Pass3d::record` builds its matrix (Vulkan `[0, 1]` depth, Y flipped).
fn view_proj() -> Mat4 {
    let view = view::look_at_mat4(Vec3::ZERO, Vec3::new(0.0, 0.0, -1.0), Vec3::Y);
    let mut proj = directx::perspective(60.0_f32.to_radians(), 1.0, 0.1, 100.0);
    proj.y_axis.y *= -1.0;
    proj * view
}

#[test]
fn keeps_a_sphere_in_front_of_the_camera() {
    let frustum = frustum_planes(view_proj());
    // Straight ahead, well inside the near/far range.
    assert!(sphere_in_frustum(&frustum, Vec3::new(0.0, 0.0, -10.0), 1.0));
}

#[test]
fn culls_a_sphere_behind_the_camera() {
    let frustum = frustum_planes(view_proj());
    // Behind the eye — the camera looks toward -Z, so +Z is out of view.
    assert!(!sphere_in_frustum(&frustum, Vec3::new(0.0, 0.0, 10.0), 1.0));
}

#[test]
fn culls_a_sphere_far_off_to_the_side() {
    let frustum = frustum_planes(view_proj());
    // At -10 depth the half-width is ~5.8 (tan(30°)·10); 100 units to the side is
    // far outside the right plane.
    assert!(!sphere_in_frustum(
        &frustum,
        Vec3::new(100.0, 0.0, -10.0),
        1.0
    ));
}

fn vertex(x: f32) -> Vertex3d {
    Vertex3d {
        position: [x, 0.0, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.0, 0.0],
    }
}

#[test]
fn merge_applies_base_vertex_and_mesh_base() {
    // Mesh 0: absolute indices (`base_vertex` 0 — the NVX2 form).
    let absolute = SceneMesh {
        vertices: (0..3).map(|i| vertex(i as f32)).collect(),
        indices: vec![0, 1, 2],
        groups: vec![MeshGroup {
            base_vertex: 0,
            base_index: 0,
            num_indices: 3,
        }],
    };
    // Mesh 1: relative indices with a base vertex — `vkCmdDrawIndexed`'s
    // `vertexOffset` semantics (the glTF/D3D12 form).
    let relative = SceneMesh {
        vertices: (0..4).map(|i| vertex(i as f32)).collect(),
        indices: vec![0, 1, 2],
        groups: vec![MeshGroup {
            base_vertex: 1,
            base_index: 0,
            num_indices: 3,
        }],
    };
    let merged = merge_meshes(&[absolute, relative]).unwrap();
    // Mesh 0 keeps its indices; mesh 1's gain +1 (base_vertex) +3 (mesh base).
    assert_eq!(merged.indices, vec![0, 1, 2, 4, 5, 6]);
    assert_eq!(merged.ranges[0].first_index, 0);
    assert_eq!(merged.ranges[0].index_count, 3);
    assert_eq!(merged.ranges[1].first_index, 3);
    assert_eq!(merged.ranges[1].index_count, 3);
}

#[test]
fn merge_rejects_malformed_geometry() {
    // An index value beyond the vertex count.
    let bad_index = SceneMesh {
        vertices: vec![vertex(0.0); 2],
        indices: vec![0, 1, 2],
        groups: vec![MeshGroup {
            base_vertex: 0,
            base_index: 0,
            num_indices: 3,
        }],
    };
    assert!(merge_meshes(&[bad_index]).is_err());

    // A base vertex pushing an otherwise valid index out of range.
    let bad_base = SceneMesh {
        vertices: vec![vertex(0.0); 3],
        indices: vec![0, 1, 2],
        groups: vec![MeshGroup {
            base_vertex: 1,
            base_index: 0,
            num_indices: 3,
        }],
    };
    assert!(merge_meshes(&[bad_base]).is_err());

    // A group whose index range overruns the index buffer.
    let bad_range = SceneMesh {
        vertices: vec![vertex(0.0); 3],
        indices: vec![0, 1, 2],
        groups: vec![MeshGroup {
            base_vertex: 0,
            base_index: 2,
            num_indices: 4,
        }],
    };
    assert!(merge_meshes(&[bad_range]).is_err());
}

#[test]
fn keeps_a_sphere_straddling_a_plane() {
    let frustum = frustum_planes(view_proj());
    // Centered just past the right edge but with a radius large enough to poke
    // back into the frustum — must be kept (conservative culling).
    let half_width = (30.0_f32.to_radians().tan()) * 10.0;
    assert!(sphere_in_frustum(
        &frustum,
        Vec3::new(half_width + 1.0, 0.0, -10.0),
        2.0,
    ));
}
