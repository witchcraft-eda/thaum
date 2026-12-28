use super::atoms::{ATOMS, find_atom};

#[test]
fn find_atom_lut_covers_every_catalog_entry() {
    for atom in ATOMS {
        let found = find_atom(atom.code)
            .unwrap_or_else(|| panic!("find_atom missed catalog entry '{}'", atom.code));

        assert_eq!(found.code, atom.code);
        assert_eq!(found.dimension, atom.dimension);
        assert_eq!(found.scale.to_bits(), atom.scale.to_bits());
    }
}
