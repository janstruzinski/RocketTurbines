from .IdealGas import IdealGas
from .Turbine1D import Turbine1D
from .TraupelLossModel import TraupelLossModel
from .RelaxedAitken import solve_with_relaxed_aitken
from SupersonicTurbineBlading.rotor.rotor_starting import calculate_starting_limit

class TurbineMap:
    def __init__(self):
        """A class to analyse Turbine1D object at off-design point, perform sweeps over RPM and PR (pressure ratio)
        and plot turbine corrected massflow vs PR map."""

        # A parameter to store sweep results in the form of a list. First object is meshgrid array with total inlet
        # temperature, second one is meshgrid array with RPM, third one is meshgrid array with PR, forth one is a
        # meshgrid array with analysis results at given PR and RPM. Each element of the last array is a tuple - its
        # first element is a dictionary with the analysis results for the whole turbine, its second element is a
        # dictionary with the blade row results for the rotor without additional losses, and the third element stores
        # Traupel loss model analysis results. Consequently, this class follows the nomenclature and conventions of
        # Turbine1D, including how analysis results are stored
        self.sweep_results = None

    def analyse_turbine(self, turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel, initial_solution, p_t0,
                        t_t0, p_downstream, RPM, starting_limit_calculations, LE_correction_for_starting=None):
        """A method to analyse turbine at off-design operation point."""

        # First calculate available results at station 0 and append them to analysis_results dictionary

        # There are few possible flow state combinations of choked/unchoked blade rows:
        # unchoked stator - unchoked rotor, choked stator - unchoked rotor, choked stator - choked rotor and
        # unchoked stator - choked rotor. For abbreviation, U means unchoked, C means choked, S means stator and
        # R means rotor. The possible combinations are thus USUR, CSUR, CSCR and USCR. At design point, the subsonic
        # turbine should be USUR and supersonic impulse turbine should be CSUR. The first solution will be obtained
        # with these assumed flow states/solution branches. It will be then checked if and blade row should unchoke or
        # choke. If yes, another solution will be obtained for correct branch, and if needed another solution branch
        # check will be performed, another solution will be obtained and so on until all flow state combinations are
        # exhausted or one of them does not converge.

        # Determine if turbine object is supersonic impulse or subsonic turbine and choose correct initial solution
        # branch
        initial_solution_branch = ...

        # Solve for p_1 and entropy rises with relaxed Aitken for initial solution branch. Use lambda to turn
        # __calculate_new_state into a function of the type x_1 = f(x_0)
        solution = ...

        # Obtain the remaining analysis results
        _, _, _, analysis_results, blade_row_results, Traupel_loss_analysis_results = \
            self.__calculate_new_state(solution, analysis_results, turbine, gas, loss_model, solution_branch)

        # Obtain rotor throat correction factor

        # Start the check-solution loop if the turbine is supersonic impulse. If assumed solution branch does not pass
        # a check, retry the solution with another branch selected. If any calculation fails to converge or none of the
        # branches is positively checked, a failure flag is produced.

        # Start the check-solution loop if the turbine is subsonic. If assumed solution branch does not pass
        # a check, retry the solution with another branch selected. If any calculation fails to converge or none of the
        # branches is positively checked, a failure flag is produced.

        # Calculate turbine power and efficiencies in case of success.

        # Perform rotor starting check in case the turbine is of impulse supersonic type and the calculation is turned
        # on

        # Calculate any other missing variables and update analysis results objects in case of success.
        analysis_results = ...
        blade_row_results = ...
        Traupel_loss_analysis_results = ...

        # In case of failure set all values in analysis_results, blade_row_results or Traupel_loss_analysis_results
        # to None. The only exception are imposed values - t_t0, p_t0, p_2, RPM and failure flag.

        # Return everything
        return analysis_results, blade_row_results, Traupel_loss_analysis_results

    def __calculate_new_state(self, initial_solution, analysis_results, turbine: Turbine1D, gas: IdealGas,
                              loss_model: TraupelLossModel, solution_branch):
        """A method to obtain new turbine state (p_1, delta_s_stator, delta_s_rotor, delta_s_rotor_additional) based on
         the initial estimate of these variables. At convergence, they should be equal. This function has several
          possible branches, as stator and rotor can be either choked or unchoked. In case the blade row is choked, its
           downstream flow angle follows from continuity equation. In case it is not choked, it follows from the stored
            blade angle."""

        # First unpack initial_solution and analysis_results
        p_1_initial, delta_s_stator_initial, delta_s_rotor_initial, delta_s_rotor_additional =\
            initial_solution[0], initial_solution[1], initial_solution[2], initial_solution[3]

        # Now calculate state at station 1

        # Depending on solution_branch, use different formulas to calculate massflow through the nozzle.
        # In case the branch with choked stator is chosen, calculate it from the throat area.

        # Calculate rotor inlet state in relative reference frame

        # Calculate p_1 if the solution branch with unchoked rotor is assumed
        p_1 = ...
        # Calculate p_1 if the solution branch with choked rotor is assumed
        p_1 = ...
        # Calculate remaining results to update the rotor blade_row_results
        blade_row_results = ...
        # Calculate mixed out state at station 2 that includes additional rotor losses

        # Calculate any other remaining variables and update analysis_results

        # Create turbine_geometry dictionary
        turbine_geometry = ...
        # Pass them to Traupel loss model and obtain results
        delta_s_stator, delta_s_rotor, delta_s_rotor_additional, Traupel_loss_analysis_results = \
            loss_model.calculate_entropy_increase(self, analysis_results, turbine_geometry, blade_row_results)

        # Assemble obtained solution
        solution = [p_1, delta_s_stator, delta_s_rotor, delta_s_rotor_additional]

        # Return solution and all dictionaries with results
        return solution, analysis_results, blade_row_results, Traupel_loss_analysis_results

    def __calculate_surface_Mach(self):
        """A method to find surface Mach numbers of the rotor blade at off-design point. This method uses the same
         vortex model as MOC blade shaping for supersonic rotor. It calculates vortex strength between rotor blades and
          derives surface Mach numbers from it. """
        M_upper, M_lower = ...
        return M_upper, M_lower

    def sweep_over_Tt0_PR_RPM(self):
        """A method to sweep over given ranges of inlet total temperature, PR and RPM to obtain off-design point
         analysis results at each combination of these variables."""

        # Create a meshgrid of t_0, PR and RPM combinations

        # Iterate over them

        # Assemble sweep results
        self.sweep_results = ...

    def plot_turbine_map(self):
        """A method to plot corrected massflow vs PR turbine map from stored sweep results."""
        ...