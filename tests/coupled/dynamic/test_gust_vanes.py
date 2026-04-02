import unittest
import numpy as np
import os
from tests.coupled.static.test_pazy_static import TestPazyCoupled


BASE_VANE_SETTINGS = {
    'n_vanes': 1,
    'streamwise_position': [-2.],
    'vertical_position': [-2.],
    'vane_parameters': [{'M': 4, 'N': 4, 'M_star': 8, 'span': 1.0, 'chord': 0.1}],
    'symmetry_condition': False,
    'vertical': False,
    'one_minus_cosine_discretisation': False,
    'consider_zeta_dot': False,
    'wingtip_refinement_panels': 0,
}


def make_generator(**overrides):
    """Set up a GustVanes generator with BASE_VANE_SETTINGS, applying any overrides.
    Bypasses settings parsing and control surface initialisation for fast geometry testing."""
    from sharpy.generators.gustvanes import GustVanes
    import copy
    s = copy.deepcopy(BASE_VANE_SETTINGS)
    s.update(overrides)
    gen = GustVanes()
    gen.settings = s
    gen.n_vanes = s['n_vanes']
    gen.vane_info = copy.deepcopy(s['vane_parameters'])
    gen.set_default_vane_settings()
    gen.get_y_coordinates()
    gen.get_dimensions()
    return gen


class TestGustVanesGenerator(unittest.TestCase):
    """
    Fast unit tests for GustVanes generator geometry logic.
    No SHARPy solve is performed — control surface initialisation is bypassed.
    Always run (no slow-test gate).
    """

    # --- y-coordinate tests ---

    def test_y_coordinates_linear_no_symmetry(self):
        gen = make_generator()
        # N=4 -> 5 nodes spanning [span/2, -span/2]
        self.assertEqual(len(gen.y_coord[0]), 5)
        np.testing.assert_almost_equal(gen.y_coord[0][0],   0.5)
        np.testing.assert_almost_equal(gen.y_coord[0][-1], -0.5)

    def test_y_coordinates_linear_with_symmetry(self):
        gen = make_generator(symmetry_condition=True)
        # With symmetry, span goes from span/2 to 0
        self.assertEqual(len(gen.y_coord[0]), 5)
        np.testing.assert_almost_equal(gen.y_coord[0][0],  0.5)
        np.testing.assert_almost_equal(gen.y_coord[0][-1], 0.0)

    def test_y_coordinates_cosine_no_symmetry_bounds(self):
        # No symmetry: full span from -span/2 to span/2
        gen = make_generator(one_minus_cosine_discretisation=True)
        np.testing.assert_almost_equal(gen.y_coord[0][0],  -0.5)
        np.testing.assert_almost_equal(gen.y_coord[0][-1],  0.5)

    def test_y_coordinates_cosine_no_symmetry_monotonic(self):
        # No symmetry: y increases from -span/2 to span/2
        gen = make_generator(one_minus_cosine_discretisation=True)
        self.assertTrue(np.all(np.diff(gen.y_coord[0]) > 0))

    def test_y_coordinates_cosine_symmetry_bounds(self):
        # Symmetry: outer half only, from span/2 down to 0
        gen = make_generator(one_minus_cosine_discretisation=True, symmetry_condition=True)
        np.testing.assert_almost_equal(gen.y_coord[0][0],  0.5)
        np.testing.assert_almost_equal(gen.y_coord[0][-1], 0.0)

    def test_y_coordinates_cosine_symmetry_monotonic(self):
        # Symmetry: y decreases from span/2 to 0 (fine at tip, coarse at y=0)
        gen = make_generator(one_minus_cosine_discretisation=True, symmetry_condition=True)
        self.assertTrue(np.all(np.diff(gen.y_coord[0]) < 0))

    # --- wingtip refinement tests ---

    def test_wingtip_refinement_adds_panels_no_symmetry(self):
        gen = make_generator(wingtip_refinement_panels=2)
        # N+1 base nodes + 2 panels at each tip = 5 + 2 + 2 = 9
        self.assertEqual(len(gen.y_coord[0]), 9)

    def test_wingtip_refinement_adds_panels_with_symmetry(self):
        gen = make_generator(wingtip_refinement_panels=2, symmetry_condition=True)
        # Only outer tip refined = 5 + 2 = 7
        self.assertEqual(len(gen.y_coord[0]), 7)

    def test_no_refinement_when_panels_zero(self):
        gen = make_generator(wingtip_refinement_panels=0)
        self.assertEqual(len(gen.y_coord[0]), 5)

    # --- dimensions tests ---

    def test_dimensions_shape(self):
        gen = make_generator()
        np.testing.assert_array_equal(gen.dimensions[0], [4, 4])  # [M, N]

    def test_dimensions_star_shape(self):
        gen = make_generator()
        np.testing.assert_array_equal(gen.dimensions_star[0], [8, 4])  # [M_star, N]

    def test_dimensions_n_matches_y_coord_length(self):
        gen = make_generator()
        # dimensions[ivane, 1] = number of panels = len(y_coord) - 1
        self.assertEqual(gen.dimensions[0, 1], len(gen.y_coord[0]) - 1)


class TestPazyCoupledDynamicWithGustVanes(TestPazyCoupled):
    """
    Integration test: gust vanes with Pazy wing in a dynamic coupled simulation.
    Compares vertical induced velocity after 3 time steps against a SHARPy v2.4 reference.

    Skipped by default. Set RUN_SLOW_TESTS=1 to run:
        RUN_SLOW_TESTS=1 python -m unittest tests.coupled.dynamic.test_gust_vanes
    """

    def tearDown(self):
        import shutil
        if os.path.isdir(self.cases_folder):
            shutil.rmtree(self.cases_folder)

    @unittest.skipUnless(os.getenv('RUN_SLOW_TESTS'), 'Set RUN_SLOW_TESTS=1 to run slow integration tests')
    def test_dynamic_aoa_symmetry_with_gust_vanes(self):
        self.setup_test_folders('gust_vanes')
        cs_deflection_file = self.route_test_dir + '/gust_vanes/gust_vane_deflections.csv'

        self.num_chordwise_panels //= 2
        self.num_spanwise_nodes //= 2
        self.n_tsteps = 3

        self.run_test(True, dynamic=True, gust_vanes=True, cs_deflection_file=cs_deflection_file)

    def evaluate_output(self):
        self.assert_induced_velocity_matches_reference(
            time_step=self.n_tsteps,
            ref_u_ind_z=-1.194651e-01
        )

    def assert_induced_velocity_matches_reference(self, time_step, ref_u_ind_z):
        """
        Check if the vertical induced velocity at a given time step matches the reference.

        Args:
            time_step (int): Index of the time step to check
            ref_u_ind_z (float): Reference vertical induced velocity [m/s]
        """
        file_path = os.path.join(self.output_folder, self.case_name,
                                 'WriteVariablesTime', 'vel_field_uind_point0.dat')
        induced_velocities = np.loadtxt(file_path)

        actual_value = induced_velocities[time_step - 1, -1]

        np.testing.assert_almost_equal(
            actual_value, ref_u_ind_z, decimal=3,
            err_msg='Induced vertical velocity differs more than 0.1% from reference value.',
            verbose=True
        )
   

if __name__ == '__main__':
    unittest.main()
