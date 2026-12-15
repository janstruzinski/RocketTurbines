from .IdealGas import IdealGas
from .Turbine1D import Turbine1D
from .TraupelLossModel import TraupelLossModel
from .RelaxedAitken import solve_with_relaxed_aitken
from SupersonicTurbineBlading.rotor.rotor_starting import calculate_starting_limit

class TurbineMap:
    def __init__(self):
        """A class to analyse Turbine1D object at off-design point, perform sweeps over RPM and PR (pressure ratio)
        and plot turbine corrected massflow vs PR map."""

        # A parameter to store sweep results in the form of a list. First object is meshgrid array with RPM, second one
        # is meshgrid array with PR, third one is meshgrid array with analysis results at given PR and RPM. Each element
        # of the last array is a tuple - its first element is a dictionary with the analysis results for the whole
        # turbine, its second element is a dictionary with the blade row results for the rotor without additional
        # losses, and the third element stores Traupel loss model analysis results. Consequently, this class follows
        # the nomenclature and conventions of Turbine1D, including how analysis results are stored
        self.sweep_results = None

    def analyse_turbine(self, turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel, initial_solution, p_0,
                        t_0, p_downstream, RPM, starting_limit_calculations, unstarted_turbine_calculations,
                        LE_correction_for_starting=None):
        """A method to analyse turbine at off-design operation point."""

        # First calculate available results at station 0

        # Now define a function that calculates entropy rises through the turbine. This is an outer numerical loop.
        # At each iteration of this function, an inner numerical loop for matching nozzles - turbine stator and rotor -
        # is solved in __match_nozzles. It allows to find the state at station 1 and massflow through the turbine.
        # Consequently, a converged flow for given entropy rise estimates is passed to TraupelLossModel to find another
        # set of entropy rise estimates. It is desirable for the inner numerical solve to start from its previous
        # solution to speed up convergence. Consequently, a list is also created to store its solution (p_1 and mdot)
        # between outer numerical loop iterations.
        inner_solution = [initial_solution[0], initial_solution[1]]
        def calculate_entropy_rise(delta_s_initial):
            # Retrieve the inner solution
            p_1_initial, mdot_initial = inner_solution[0], inner_solution[1]
            # Match nozzles to obtain state at station 1 and mdot through the turbine
            analysis_results, blade_row_results = self.__match_nozzles(...)
            # Call TraupelLossModel to get new entropy rises and return them
            delta_s_stator, delta_s_rotor, delta_s_rotor_additional, Traupel_loss_analysis_results = ...
            return (delta_s_stator, delta_s_rotor, delta_s_rotor_additional, analysis_results, blade_row_results,
                    Traupel_loss_analysis_results)

        # Solve for entropy rises with relaxed Aitken
        delta_s_solution = ...
        # Obtain the remaining analysis results
        _, _, _, analysis_results, blade_row_results, Traupel_loss_analysis_results = \
            calculate_entropy_rise(delta_s_solution)
        # Calculate turbine power and efficiencies

        # Calculate any missing variables and update analysis results objects
        analysis_results = ...
        blade_row_results = ...
        Traupel_loss_analysis_results = ...
        # Return them
        return analysis_results, blade_row_results, Traupel_loss_analysis_results

    def __match_nozzles(self, initial_solution, delta_s):
        """A method to match nozzles. Both stator and rotor in the turbine are nozzles, so turbine analysis is
         essentially a nozzle matching problem for given boundary conditions and entropy increases through the nozzles.
         This method contains a numerical loop to find the state at station 1 and massflow through the turbine."""

        # First define a function to get stator and rotor residuals
        def calculate_mdot_residuals(x_0):
            # Unpack x_0
            p_1_estimate, mdot_estimate = x_0[0], x_0[1]
            # Get residual from the stator
            stator_residual, stator_results = ...
            # Apply turbine starting calculations
            ...
            # Get residual from the rotor
            rotor_residual, rotor_results = ...
            # If unstarted turbine calculations are turned on, get reference state for the rotor as if unstarting did
            # not happen. In case these are switched off, rotor reference results are the same as rotor results. The
            # reason reference state is obtained is because it is assumed that for unstarted rotor the entropy rises
            # stay the same as for the started rotor. Consequently, started rotor reference state is needed for the
            # TraupelLossModel.
            _, rotor_results_reference = ...
            # Return all results
            return stator_residual, rotor_residual, stator_results, rotor_results, rotor_results_reference

        # Solve for p_1 and mdot. In this case, we only get a residual instead of a new estimate, so least_squares is
        # used with Newton scheme as fallback
        solution = ...

        # Verify the solution

        # Get remaining results
        _, _, stator_results, rotor_results = calculate_mdot_residuals(solution)

        # Pack them into analysis_results
        analysis_results = ...
        # Calculate blade row results for the rotor after applying delta_s_rotor_additional and pack them into
        # blade_row_results. Blade row results are always calculated for the reference rotor results.
        blade_row_results = ...

        # Return all dictionaries with results
        return analysis_results, blade_row_results

    def __calculate_nozzle_residual(self):
        """A method that allows to analyse the nozzle (which is either a stator or a rotor) and calculate its massflow
         residual from given upstream and downstream boundary conditions and flow through the turbine."""
        mdot_nozzle = ...
        return mdot_nozzle

    def __calculate_surface_Mach(self):
        """A method to find surface Mach numbers of the rotor blade at off-design point. This method uses the same
         vortex model as MOC blade shaping for supersonic rotor. It calculates vortex strength between rotor blades and
          derives surface Mach numbers from it. """
        M_upper, M_lower = ...
        return M_upper, M_lower

    def sweep_over_PR_and_RPM(self):
        """A method to sweep over given ranges of PR and RPM to obtain off-design point analysis results at each
        combination of PR and RPM."""

        # Create a meshgrid of PR and RPM combinations

        # Iterate over them

        # Assemble sweep results
        self.sweep_results = ...

    def plot_turbine_map(self):
        """A method to plot corrected massflow vs PR turbine map from stored sweep results."""
        ...