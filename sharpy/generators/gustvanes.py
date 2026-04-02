import numpy as np
import sharpy.utils.generator_interface as generator_interface
import sharpy.utils.settings as settings
import sharpy.utils.algebra as algebra
from sharpy.aero.models.aerogrid import generate_strip


@generator_interface.generator
class GustVanes(generator_interface.BaseGenerator):
    """
    ``GustVanes`` generator.

    This generator sets up a specified number of gust vanes that are oscillated by a previously defined
    deflection signal. These oscillating gust vanes reproduce the gust generation mechanism used in wind
    tunnel experiments. For each vane, a new aerogrid surface including a wake is added to the
    ``Aerogrid`` solver.

    No structure is assigned to a gust vane surface as vanes are assumed rigid and their structural state
    is of no interest. A sufficient wake length (``M_star`` in ``vane_parameters``) is required to avoid
    numerical issues caused by the interaction of the wing wake with the gust vane wakes, particularly
    near their tips.

    The generator is activated at runtime by the ``Aerogrid`` solver. It is called once per time step
    via ``generate_zeta``, which updates the panel coordinates and velocities of the vane surfaces.

    """
    generator_id = 'GustVanes'
    generator_classification = 'runtime'

    settings_types = dict()
    settings_default = dict()
    settings_description = dict()
    settings_options = dict()

    settings_types['n_vanes'] = 'int'
    settings_default['n_vanes'] = 1
    settings_description['n_vanes'] = 'Number of gust vanes to be generated'

    settings_types['streamwise_position'] = 'list(float)'
    settings_default['streamwise_position'] = [-2.]
    settings_description['streamwise_position'] = 'List of streamwise coordinates of each gust vane leading edge'

    settings_types['vertical_position'] = 'list(float)'
    settings_default['vertical_position'] = [-2.]
    settings_description['vertical_position'] = 'List of vertical coordinates of each gust vane leading edge'

    settings_types['vane_parameters'] = 'list(dict)'
    settings_default['vane_parameters'] = [{'M': 4,'N': 20, 'M_star': 40, 'span': 10., 'chord': 0.1,}]
    settings_description['vane_parameters'] = ('List of dicts, one per vane, each containing: '
                                               '``M`` (chordwise panels), ``N`` (spanwise panels), '
                                               '``M_star`` (wake panels), ``span`` [m], ``chord`` [m], '
                                               'and ``control_surface_deflection_generator_settings`` '
                                               '(dict with keys ``dt`` and ``deflection_file``).')

    settings_types['symmetry_condition'] = 'bool'
    settings_default['symmetry_condition'] = False
    settings_description['symmetry_condition'] = 'If ``True``, symmetry is enforced at global x-z-plane at y = 0'
        
    settings_types['vertical'] = 'bool'
    settings_default['vertical'] = False
    settings_description['vertical'] = 'If ``True``, gust vanes are oriented vertically.'

    settings_types['one_minus_cosine_discretisation'] = 'bool'
    settings_default['one_minus_cosine_discretisation'] = False
    settings_description['one_minus_cosine_discretisation'] = 'If ``True``, gust vanes are discretised in a 1-cosine shape in spanwise direction.'

    settings_types['consider_zeta_dot'] = 'bool'
    settings_default['consider_zeta_dot'] = False
    settings_description['consider_zeta_dot'] = 'If ``True``, gust vanes consider the velocity of the lifting surfaces in the UVLM.'

    settings_types['wingtip_refinement_panels'] = 'int'
    settings_default['wingtip_refinement_panels'] = 3
    settings_description['wingtip_refinement_panels'] = ('Number of panels used to subdivide the outermost spanwise panel '
                                                         'at each wingtip to reduce wake roll-up instabilities. '
                                                         'Set to ``0`` to disable refinement.')


    def __init__(self):
        self.settings = None
        self.vane_info = None
        self.dimensions = None
        self.dimensions_star = None
        self.cs_generators = [] 
        self.y_coord = []

    def initialise(self, in_dict, **kwargs):
        """
        Parse and validate settings, then set up the generator state.

        Args:
            in_dict (dict): Settings dictionary. Must contain all required keys
                defined in ``settings_types``. Each entry in ``vane_parameters``
                must include ``control_surface_deflection_generator_settings``.
        """
        self.settings = in_dict
        settings.to_custom_types(self.settings, self.settings_types, self.settings_default, no_ctype=True,
                                 options=self.settings_options)
        self.n_vanes = self.settings['n_vanes']
        self.vane_info = self.settings['vane_parameters']

        self.set_default_vane_settings()
        self.init_control_surfaces()
        self.get_y_coordinates()
        self.get_dimensions()

    def get_y_coordinates(self):
        """
        Compute spanwise node positions for each vane and store in ``self.y_coord``.

        For linear discretisation, nodes are evenly spaced from ``span/2`` to
        ``-span/2`` (or ``0`` with symmetry). Wingtip refinement is applied afterwards if enabled.
        """
        for ivane in range(self.n_vanes):
            if self.settings['one_minus_cosine_discretisation']:
                N, span = self.vane_info[ivane]['N'], self.vane_info[ivane]['span']
                # Full 1-cosine: fine at both tips, coarse in middle.
                # With symmetry: second half only (domain 1->0.5), fine at tip, coarse at y=0.
                domain = np.linspace(1, 0.5, N+1) if self.settings['symmetry_condition'] \
                    else np.linspace(0, 1, N+1)
                y_coord = 0.5*(1.0 - np.cos(domain*np.pi)) * span - span/2
                self.y_coord.append(y_coord)
            else:
                # Starts at y = 0 if symmetry condition is enforced
                self.y_coord.append(np.linspace(self.vane_info[ivane]['span']/2,
                    -self.vane_info[ivane]['span']/2*int(not self.settings["symmetry_condition"]),
                    self.vane_info[ivane]['N']+1))

            if self.settings['wingtip_refinement_panels'] > 0:
                self.refine_wingtip_discretisation(ivane)
            

    def refine_wingtip_discretisation(self, ivane):
        """
        Refine the spanwise grid at the wingtip of vane ``ivane``.

        The outermost panel is subdivided into ``wingtip_refinement_panels + 1``
        uniform sub-panels. This reduces wake roll-up instabilities that can
        occur when the tip panel is too coarse relative to the inner panels.

        Args:
            ivane (int): Index of the vane to refine.
        """
        delta_y_refined = (self.y_coord[ivane][1] - self.y_coord[ivane][0])\
             / (self.settings['wingtip_refinement_panels'] + 1)

        y_coord_refinement_panels = np.array([self.y_coord[ivane][0] + (i + 1) * delta_y_refined \
            for i in range(self.settings['wingtip_refinement_panels'])])

        self.y_coord[ivane] = np.insert(self.y_coord[ivane], 1,y_coord_refinement_panels)
        
        if not self.settings["symmetry_condition"]:
            self.y_coord[ivane] = np.insert(self.y_coord[ivane], -1,  -np.flip(y_coord_refinement_panels))


    def set_default_vane_settings(self):
        """
        Populate each vane's parameter dict with aerodynamic and structural defaults.

        Sets geometry defaults (zero sweep, twist, elastic axis offset) and the
        beam orientation (``beam_psi``) required by ``generate_strip``. Horizontal
        vanes have their span along the y-axis; vertical vanes along z. The
        ``beam_coord`` origin is set to the leading-edge position from the
        ``streamwise_position`` and ``vertical_position`` settings.
        """
        beam_cab = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]) if self.settings['vertical'] \
            else np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]])
        defaults = {
            'sweep': 0, 'twist': 0, 'eaxis': 0, 'airfoil': 0,
            'beam_psi': algebra.rotation2crv(beam_cab),
            'psi_dot': [0., 0., 0.],
            'pos_dot': [0., 0., 0.],
            'cga': np.eye(3),
            'M_distribution': 'uniform',
        }
        for ivane in range(self.n_vanes):
            self.vane_info[ivane].update(defaults)
            self.vane_info[ivane]['beam_coord'] = [self.settings['streamwise_position'][ivane],
                                                   0.,
                                                   self.settings['vertical_position'][ivane]]


    def get_dimensions(self):
        """
        Store chordwise and spanwise panel counts in ``self.dimensions`` and
        ``self.dimensions_star`` including a possible wingtip refinement.
        """
        self.dimensions = np.zeros((self.n_vanes, 2), dtype=int)
        self.dimensions_star = self.dimensions.copy()
        for ivane in range(self.n_vanes):
            self.dimensions[ivane, :] = [self.vane_info[ivane]['M'], len(self.y_coord[ivane])-1]
            self.dimensions_star[ivane, :] = [self.vane_info[ivane]['M_star'],  self.dimensions[ivane, 1]]

    def init_control_surfaces(self):
        """
        Initialise a ``DynamicControlSurface`` generator for each vane.

        Each vane uses its entire chord as a control surface rotating about the
        quarter-chord hinge. The deflection time series is loaded from the file
        specified in ``control_surface_deflection_generator_settings`` inside
        each vane's parameter dict.

        Raises:
            ValueError: If ``control_surface_deflection_generator_settings`` is
                missing from a vane's parameter dict.
        """
        for ivane in range(self.n_vanes):
            self.vane_info[ivane]['control_surface'] = {
                'control_surface_type': 'dynamic',
                'hinge_coords': 0.25,
                'chord': self.vane_info[ivane]['M'],
                'deflection': 0,
                'deflection_dot': 0,
            }
            self.cs_generators.append(generator_interface.generator_from_string('DynamicControlSurface')())
            try:
                self.cs_generators[ivane].initialise(
                    self.vane_info[ivane]['control_surface_deflection_generator_settings']
                )
            except KeyError as e:
                raise ValueError(
                    f'vane_parameters[{ivane}] is missing required key: {e}. '
                    f'Provide control_surface_deflection_generator_settings with '
                    f'keys "dt" and "deflection_file".'
                ) from e

    def generate_zeta(self, iteration, aero_tstep, airfoil_db, freestream_dir = np.array([1., 0., 0.])):
        """
        Compute and assign panel coordinates ``zeta`` and velocities ``zeta_dot``
        for all vane surfaces in ``aero_tstep``.

        Vane surfaces occupy the last ``n_vanes`` slots of ``aero_tstep.zeta``.
        Each spanwise strip is generated by ``generate_strip`` after updating the
        beam origin to the current node position. The control surface deflection
        is updated at every iteration except the first (``iteration == 0``).

        Args:
            iteration (int): Current time step index.
            aero_tstep: Aerodynamic time step object whose ``zeta`` and
                ``zeta_dot`` arrays are updated in place.
            airfoil_db: Airfoil database passed through to ``generate_strip``.
            freestream_dir (np.ndarray): Unit vector of the freestream direction.
                Defaults to ``[1, 0, 0]``.
        """
        if iteration > 0:
            self.update_cs_deflection_and_rate(iteration)
        for ivane in range(self.n_vanes):
            for inode in range(self.dimensions[ivane, 1] + 1):
                if not self.settings['vertical']:
                    self.vane_info[ivane]['beam_coord'][1] = self.y_coord[ivane][inode]
                else:
                    self.vane_info[ivane]['beam_coord'][2] = self.y_coord[ivane][inode]
                    self.vane_info[ivane]['beam_coord'][1] = self.settings['vertical_position'][ivane]

                (aero_tstep.zeta[aero_tstep.n_surf - self.n_vanes + ivane][:, :, inode],
                        aero_tstep.zeta_dot[aero_tstep.n_surf - self.n_vanes + ivane][:, :, inode]) = (
                            generate_strip(self.vane_info[ivane],
                                            airfoil_db,
                                            True,
                                            None,
                                            orientation_in=freestream_dir,
                                            calculate_zeta_dot=self.settings['consider_zeta_dot']))

    def update_cs_deflection_and_rate(self, iteration):
        """
        Update the control surface deflection and deflection rate for all vanes.

        Reads the deflection and its time derivative at ``iteration`` from each
        vane's ``DynamicControlSurface`` generator and writes them into the
        vane's ``control_surface`` dict. This dict is used by ``generate_strip``.

        Args:
            iteration (int): Current time step index.
        """
        for ivane in range(self.n_vanes):
            self.vane_info[ivane]['control_surface']['deflection'], self.vane_info[ivane]['control_surface']['deflection_dot'] = \
                                    self.cs_generators[ivane]({'it': iteration})
