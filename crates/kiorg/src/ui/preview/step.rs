//! STEP file loader that produces a [`MeshMeta`] for the shared mesh preview.
//!
//! Parsed with [`truck_stepio`] and tessellated with [`truck_meshalgo`].

use std::sync::Arc;

use glam::DVec3;
use truck_meshalgo::prelude::*;
use truck_stepio::r#in::Table;

use crate::models::dir_entry::DirEntryMeta;
use crate::models::preview_content::{MeshMeta, TriangleCount};
use crate::ui::preview::mesh::{self, MeshAccumulator};

/// Load a STEP/STP file, tessellate its shells, and return mesh preview metadata.
pub fn load(entry: DirEntryMeta) -> Result<MeshMeta, String> {
    let (title, file_id) = mesh::identity(&entry);
    let text = std::fs::read_to_string(&entry.path)
        .map_err(|e| format!("failed to read STEP file: {e}"))?;
    // STEP text is not 50 B/tri, so the STL byte-size gate would raise the
    // cap for a large file that may contain only a few shells.
    parse_step(&text, title, file_id, mesh::PREVIEW_TRIANGLES)
}

fn parse_step(
    step: &str,
    title: String,
    file_id: Arc<str>,
    cap: usize,
) -> Result<MeshMeta, String> {
    let table = Table::from_step(step).ok_or_else(|| "failed to parse STEP file".to_string())?;
    if table.shell.is_empty() {
        return Err("STEP file contains no shells to tessellate".into());
    }

    // `shell` is a HashMap, so values() order changes across processes.
    let mut shell_ids: Vec<u64> = table.shell.keys().copied().collect();
    shell_ids.sort_unstable();

    let mut acc = MeshAccumulator::with_cap(cap);
    // STEP coordinates are often far from the origin, and f32 ulps there are
    // larger than the part. Vertices are translated by a point on the part in
    // f64 before the f32 cast; `finish` then recenters on the f32 AABB.
    let mut origin: Option<DVec3> = None;
    let mut triangle_count = 0usize;
    let mut counted_all = true;

    for id in shell_ids {
        if acc.is_full() {
            counted_all = false;
            break;
        }
        let shell = &table.shell[&id];
        let compressed = table
            .to_compressed_shell(shell)
            .map_err(|e| format!("failed to convert STEP shell: {e}"))?;
        // Tolerance is a fraction of the B-rep vertex AABB, not a coarse mesh.
        let tol = tessellation_tolerance(&compressed.vertices);
        let poly = compressed.robust_triangulation(tol).to_polygon();
        if origin.is_none() {
            origin = poly.positions().iter().map(dvec3).find(|p| p.is_finite());
        }
        let Some(origin) = origin else {
            continue;
        };
        if !collect_polygon(&poly, origin, &mut acc, &mut triangle_count) {
            counted_all = false;
            break;
        }
    }

    // `triangle_count` includes the shell that crossed the cap, not shells
    // that were never tessellated, so it is a lower bound when `!counted_all`.
    let count = if counted_all {
        TriangleCount::Exact(triangle_count)
    } else {
        TriangleCount::AtLeast(triangle_count)
    };
    acc.finish(title, file_id, "STEP", count)
}

fn tessellation_tolerance(vertices: &[Point3]) -> f64 {
    let diameter = vertices.iter().collect::<BoundingBox<_>>().diameter();
    if !diameter.is_finite() || diameter <= 0.0 {
        return 0.05;
    }
    (diameter * 0.005).max(TOLERANCE * 2.0)
}

/// Push triangles until the accumulator is full. Faces past the cap are
/// counted but not copied, so one dense shell cannot fill memory with the
/// whole tessellation. Returns `false` when any face was left out.
fn collect_polygon(
    poly: &PolygonMesh,
    origin: DVec3,
    acc: &mut MeshAccumulator,
    triangle_count: &mut usize,
) -> bool {
    let positions = poly.positions();
    let normals = poly.normals();
    let faces = poly.tri_faces();
    acc.reserve_triangles(faces.len());
    let mut stored_all = true;
    for face in faces {
        *triangle_count += 1;
        if acc.is_full() {
            stored_all = false;
            continue;
        }
        let [v0, v1, v2] = face.map(|corner| {
            (dvec3(&positions[corner.pos]) - origin)
                .as_vec3()
                .to_array()
        });
        let corner_normals = face.map(|corner| {
            corner
                .nor
                .and_then(|i| normals.get(i))
                .map(|n| [n.x as f32, n.y as f32, n.z as f32])
        });
        // Non-finite corners are rejected and recorded as skipped here.
        acc.push_triangle_with_normals(corner_normals, v0, v1, v2);
    }
    stored_all
}

fn dvec3(p: &Point3) -> DVec3 {
    DVec3::new(p.x, p.y, p.z)
}

#[cfg(test)]
mod tests {
    use super::*;
    use truck_modeling::{Solid, builder};
    use truck_stepio::out::{CompleteStepDisplay, StepHeaderDescriptor, StepModels};

    fn box_solid(corner: Point3, size: Vector3) -> Solid {
        let v = builder::vertex(corner);
        let e = builder::tsweep(&v, Vector3::new(size.x, 0.0, 0.0));
        let f = builder::tsweep(&e, Vector3::new(0.0, size.y, 0.0));
        builder::tsweep(&f, Vector3::new(0.0, 0.0, size.z))
    }

    fn step_text(solids: &[Solid]) -> String {
        let compressed: Vec<_> = solids.iter().map(Solid::compress).collect();
        CompleteStepDisplay::new(
            StepModels::from_iter(&compressed),
            StepHeaderDescriptor {
                file_name: "test.step".into(),
                ..Default::default()
            },
        )
        .to_string()
    }

    fn parse(step: &str, cap: usize) -> MeshMeta {
        parse_step(step, "test.step".into(), Arc::from("test.step"), cap).unwrap()
    }

    #[test]
    fn parse_modeled_cube() {
        let step = step_text(&[box_solid(
            Point3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 1.0, 1.0),
        )]);
        let mesh = parse(&step, mesh::PREVIEW_TRIANGLES);
        assert_eq!(mesh.format, "STEP");
        assert!(
            matches!(mesh.triangle_count, TriangleCount::Exact(n) if n >= 12),
            "expected a tessellated cube, got {:?}",
            mesh.triangle_count
        );
        assert!(!mesh.vertices.is_empty());
        assert!(!mesh.is_truncated());
    }

    #[test]
    fn far_origin_cube_keeps_its_size() {
        let step = step_text(&[box_solid(
            Point3::new(1.0e8, -2.0e8, 3.0e8),
            Vector3::new(1.0, 1.0, 1.0),
        )]);
        let mesh = parse(&step, mesh::PREVIEW_TRIANGLES);
        for extent in mesh.extents {
            assert!(
                (extent - 1.0).abs() < 1.0e-3,
                "far STEP cube collapsed to extent {extent}"
            );
        }
    }

    #[test]
    fn capped_preview_keeps_the_lowest_shell_id() {
        let step = step_text(&[
            box_solid(Point3::new(0.0, 0.0, 0.0), Vector3::new(1.0, 1.0, 1.0)),
            box_solid(Point3::new(20.0, 0.0, 0.0), Vector3::new(5.0, 1.0, 1.0)),
        ]);

        let table = Table::from_step(&step).expect("step");
        let mut ids: Vec<u64> = table.shell.keys().copied().collect();
        ids.sort_unstable();
        assert!(ids.len() >= 2, "expected two shells, got {}", ids.len());

        let mesh = parse(&step, 1);
        assert_eq!(mesh.displayed_triangles(), 1);
        assert!(matches!(mesh.triangle_count, TriangleCount::AtLeast(n) if n > 1));
        assert!(mesh.is_truncated());

        let compressed = table.to_compressed_shell(&table.shell[&ids[0]]).unwrap();
        let tol = tessellation_tolerance(&compressed.vertices);
        let poly = compressed.robust_triangulation(tol).to_polygon();
        let corners = poly.tri_faces()[0].map(|c| dvec3(&poly.positions()[c.pos]));
        let min = corners[0].min(corners[1]).min(corners[2]);
        let max = corners[0].max(corners[1]).max(corners[2]);
        let expected = (max - min).as_vec3().to_array();
        for (axis, (got, exp)) in mesh.extents.iter().zip(expected).enumerate() {
            assert!(
                (got - exp).abs() < 1.0e-3,
                "axis {axis}: preview {got} != lowest shell {exp}"
            );
        }
    }
}
