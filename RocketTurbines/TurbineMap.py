from .IdealGas import IdealGas
from .Turbine1D import Turbine1D
from .TraupelLossModel import TraupelLossModel
from .RelaxedAitken import solve_with_relaxed_aitken
import numpy as np
from scipy.optimize import least_squares, toms748
from SupersonicTurbineBlading import calculate_leading_edge_entry_conditions
from SupersonicTurbineBlading.gas_dynamics import isentropic_area_ratio
from SupersonicTurbineBlading.rotor.rotor_starting import (calculate_starting_flow_reduction,
                                                         calculate_starting_limit)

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
                        t_t0, p_downstream, RPM, starting_limit_calculations, LE_correction_for_starting=None,
                        entropy_fraction_at_rotor_throat=0):
        """A method to analyse turbine at off-design operation point. It solves for inter-row pressure and the three
         entropy rises for given total inlet conditions, RPM and static downstream pressure. The method selects the
         correct solution branch taking choking into account. Stator choking calculations assume an isentropic throat.

        :param Turbine1D turbine: Turbine1D object with fixed geometry, throat areas and stored on-design sizing results.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param TraupelLossModel loss_model: Loss model used by __calculate_new_state.
        :param array_like initial_solution: Estimates of p_1 (Pa), delta_s_stator, delta_s_rotor and
         delta_s_rotor_additional (J/(kg K)), or None to use the on-design sizing results.
        :param float p_t0: Inlet total pressure, Pa.
        :param float t_t0: Inlet total temperature, K.
        :param float p_downstream: Outlet static pressure p_2, Pa.
        :param float RPM: Rotor speed in rotations per minute, 1/min.
        :param bool starting_limit_calculations: Boolean whether supersonic rotor starting check is performed.
        :param bool or None LE_correction_for_starting: Boolean whether LE correction should be applied for rotor
         starting check. Default None uses the same choice as stored in passed Turbine1D object.
        :param float entropy_fraction_at_rotor_throat: Fraction of aerodynamic rotor entropy at its throat, [0, 1].
         By default, zero, which means choking check is done for inviscid case.
        :return: Analysis, blade-row and Traupel loss result dictionaries. Failed points retain only imposed
         T_t0, p_t0, p_2, RPM and the converged/failure_reason flags; other entries are None.
        :rtype: tuple[dict, dict, dict]
        :raises ValueError: If boundary conditions, rotor throat entropy fraction or initial solution are invalid.
        """

        # Check the imposed conditions before solving: expansion requires p_t0 > p_downstream, and the total
        # temperature, pressures and RPM must be finite and positive. Reject invalid inputs.
        if (not np.all(np.isfinite([p_t0, t_t0, p_downstream, RPM]))
                or min(p_t0, t_t0, p_downstream, RPM) <= 0 or p_t0 <= p_downstream):
            raise ValueError("Positive inlet conditions and RPM, with p_t0 > p_downstream, are required.")
        # Check whether the rotor throat entropy fraction is between 0 and 1. A nonfinite fraction or one outside [0, 1]
        # cannot be used to calculate throat total pressure.
        if (not np.isfinite(entropy_fraction_at_rotor_throat) or np.less(entropy_fraction_at_rotor_throat, 0)
                or np.greater(entropy_fraction_at_rotor_throat, 1)):
            raise ValueError("Rotor throat entropy fraction must be between zero and one.")

        # Retrieve on-design point analysis results
        design_analysis_results = turbine.analysis_results_at_design_point

        # Use the stored on-design sizing results if no initial solution was supplied. Otherwise keep the
        # supplied estimates. Copy them so neither a solver nor a branch change modifies the caller's array.
        if initial_solution is None:
            initial_solution = [design_analysis_results[key] for key in
                                ("p_1", "delta_s_stator", "delta_s_rotor", "delta_s_rotor_additional")]
        initial_solution = np.array(initial_solution, dtype=float, copy=True)
        # Check that the supplied vector contains exactly one pressure and the three entropy rises.
        if initial_solution.shape != (4,):
            raise ValueError("initial_solution must contain p_1 and three entropy rises.")

        # Determine solution scales and bounds for the Aitken iterations or least_squares function.
        # Entropy estimates are floored at 1.
        solution_scales = np.concatenate(([p_t0], np.maximum(initial_solution[1:], 1.)))
        # Apply the same entropy upper bounds as Turbine1D: five times the larger of each scale and estimate.
        # p_1 must be smaller than p_t0, but higher than absolute zero.
        solution_bounds = (
            np.array([1e-12 * p_t0, 0., 0., 0.]),
            np.concatenate(([p_t0], np.multiply(5, np.maximum(solution_scales[1:], initial_solution[1:])))))

        # Check that the initial solution is finite and lies between lower and upper bounds. Every solution branch
        # (that is, assumed combination of choked/unchoked blade rows) will start from this same valid initial solution.
        if (not np.all(np.isfinite(initial_solution)) or np.any(np.less(initial_solution, solution_bounds[0]))
                or np.any(np.greater(initial_solution, solution_bounds[1]))):
            raise ValueError("Initial solution must be finite and between upper and lower solution bounds")

        # Create analysis result dictionaries
        imposed_analysis_results = dict(T_t0=t_t0, p_t0=p_t0, p_2=p_downstream, RPM=RPM)
        analysis_results = dict.fromkeys(design_analysis_results)
        analysis_results.update(imposed_analysis_results, gas=gas, loss_model=loss_model, h_t0=gas.Cp*t_t0,
                                h_t1=gas.Cp*t_t0, omega=2*np.pi*RPM/60, u=2*np.pi*RPM/60*turbine.R_Euler,
                                C_rotor=0., entropy_fraction_at_rotor_throat=float(entropy_fraction_at_rotor_throat))
        blade_row_results = dict.fromkeys(turbine.blade_row_results_at_design_point)
        Traupel_loss_analysis_results = dict.fromkeys(turbine.loss_model_results_at_design_point)
        failure_reason = None

        # Create analysis_results copy, which prevents one solution trial or branch from
        # leaving calculated flow values in the input dictionary used by another trial or branch.
        known_analysis_results: dict = analysis_results.copy()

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
        # branch. Use M_s1 from the stored on-design analysis results for this. M_s1 > 1 means supersonic impulse
        # turbine and calculations start with CSUR solution branch. Otherwise the turbine is subsonic and calculations
        # start with USUR solution branch.
        supersonic_turbine = float(design_analysis_results["M_s1"]) > 1
        initial_solution_branch = "CSUR" if supersonic_turbine else "USUR"

        # Try to obtain the solution
        try:
            # First do this for an initial branch
            solution = \
                self.__solve_solution_branch(initial_solution_branch, initial_solution, known_analysis_results, turbine,
                                             gas, loss_model, solution_scales, solution_bounds)
            # Obtain the remaining analysis results
            _, analysis_results, blade_row_results, Traupel_loss_analysis_results = \
                self.__calculate_new_state(solution, known_analysis_results.copy(), turbine, gas, loss_model,
                                           initial_solution_branch)

            # Obtain rotor throat area correction factor. For subsonic turbine, it is zero.
            C_rotor = 0.
            # For supersonic turbine, it can be obtained from SupersonicTurbineBlading library based on gamma and
            # radius ratio of rotor blade upper and lower surfaces. Ordinary geometry keeps C_rotor=0.
            if supersonic_turbine:
                rotor_surface_radius_ratio = turbine.rotor_R_ratio
                C_rotor = calculate_starting_flow_reduction(rotor_surface_radius_ratio, gas.gamma)
            # Pass this correction to analysis_results. It will be used for all checks of solution branches from now on.
            known_analysis_results["C_rotor"] = C_rotor
            analysis_results["C_rotor"] = C_rotor

            # Perform solution branch check. Start from the already converged solution for the assumed branch.
            # If assumed solution branch does not pass a check, the function below retries the solution with
            # another branch selected. If any calculation fails to converge or none of the branches is positively
            # checked, a failure flag is produced.
            solution_branch, analysis_results, blade_row_results, Traupel_loss_analysis_results, failure_reason = \
                self.__check_solution_branch(initial_solution_branch, analysis_results, blade_row_results,
                                             Traupel_loss_analysis_results, initial_solution, known_analysis_results,
                                             turbine, gas, loss_model, solution_scales, solution_bounds)
            # If failure occurs, raise an error
            if failure_reason is not None:
                raise RuntimeError(failure_reason)

            # In case of success, get turbine power and efficiencies. First calculate total enthalpy drop. This already
            # includes all the losses.
            delta_h_t = analysis_results["h_t0"]-analysis_results["h_t2"]
            # Sum all three entropy rises for the polytropic efficiencies, using the same definitions as Turbine1D.
            total_entropy_rise = sum(analysis_results[key] for key in
                                     ("delta_s_stator", "delta_s_rotor", "delta_s_rotor_additional"))
            # Obtain ideal enthalpy drops from isentropic expansion from the inlet total state to actual outlet total
            # and static pressures. These reference enthalpy drops determine total-to-total and total-to-static
            # isentropic efficiencies.
            h_t2_ideal = analysis_results["h_t0"] * (analysis_results["p_t2"] / p_t0)**(gas.R / gas.Cp)
            h_2_ideal = analysis_results["h_t0"] * (p_downstream / p_t0)**(gas.R / gas.Cp)
            log_total_enthalpy_ratio = np.log(analysis_results["h_t2"] / analysis_results["h_t0"])
            log_total_to_static_enthalpy_ratio = np.log(analysis_results["h_2"] / analysis_results["h_t0"])
            # Now calculate shaft power, work coefficients and efficiencies and update analysis results.
            analysis_results.update(delta_h_t=delta_h_t, P_shaft=analysis_results["mdot_total"] * delta_h_t,
                psi_tt=delta_h_t / analysis_results["u"]**2,
                psi_tt_ideal=(analysis_results["h_t0"] - h_t2_ideal) / analysis_results["u"]**2,
                eta_tt=delta_h_t / (analysis_results["h_t0"] - h_t2_ideal),
                eta_ts=delta_h_t / (analysis_results["h_t0"] - h_2_ideal),
                eta_poly_tt=log_total_enthalpy_ratio / (log_total_enthalpy_ratio-total_entropy_rise / gas.Cp),
                eta_poly_ts=delta_h_t / ((analysis_results["h_t0"] - analysis_results["h_2"])*(
                    1 - total_entropy_rise / (gas.Cp * log_total_to_static_enthalpy_ratio))))

            # Create a dictionary to hold rotor starting analysis results
            starting_analysis_results = dict(started_turbine=None, M_r1_max_start=None,
                M_r1_ref_start=None, M_rotor_upper_surface=None, M_rotor_lower_surface=None,
                starting_analysis_message=None)
            # Check rotor starting only for supersonic geometry, if requested, and if supersonic rotor
            # inlet Mach is above 1. Otherwise, related fields in the analysis_results will be None.
            if supersonic_turbine and starting_limit_calculations and analysis_results["M_r1"] > 1:
                starting_analysis_results = self.__check_turbine_starting(
                    turbine, gas, analysis_results, LE_correction_for_starting)
            # Append the starting analysis results to the turbine analysis results.
            analysis_results.update(starting_analysis_results)

            # Calculate any other missing variables and update analysis results objects as well
            analysis_results.update(converged=True, failure_reason=None, solution_branch=solution_branch,
                stator_choked=solution_branch[0] == "C", rotor_choked=solution_branch[2] == "C", C_rotor=C_rotor,
                mdot_corrected=analysis_results["mdot_total"]*np.sqrt(t_t0/288.15)/(p_t0/101325.),
                PR_tt=p_t0/analysis_results["p_t2"], PR_ts=p_t0/p_downstream,
                PR_ss=analysis_results["p_0"]/p_downstream, p_t0_over_p_2=p_t0/p_downstream,
                p_0_over_p_2=analysis_results["p_0"]/p_downstream)

        # It may happen that calculations above will return an error. In case of such failure, stop the calculations
        # and keep a specific failure reason if one was already assigned; otherwise identify the point as unconverged.
        # Do not solve another branch after failure, since determining if assumed branch is correct requires a converged
        # solution
        except (ValueError, RuntimeError, ArithmeticError):
            failure_reason = failure_reason or "unconverged solution"

        # In case of failure set all values in analysis_results, blade_row_results or Traupel_loss_analysis_results
        # to None. The only exception are imposed values - t_t0, p_t0, p_2, RPM and failure flag. To do so, check
        # whether any failure reason was recorded. Clear all calculated values in that case, including
        # values from an earlier attempted solution branch, while retaining the imposed conditions like RPM or
        # total inlet pressure, as well as failure flags.
        if failure_reason is not None:
            # Set all values in analysis results dictionaries to None
            analysis_results = dict.fromkeys({*design_analysis_results, *analysis_results,
                "solution_branch", "stator_choked", "rotor_choked", "C_rotor", "mdot_corrected",
                "PR_tt", "PR_ts", "PR_ss", "started_turbine", "M_r1_max_start",
                "M_r1_ref_start", "M_rotor_upper_surface", "M_rotor_lower_surface", "starting_analysis_message"})
            blade_row_results = dict.fromkeys({*turbine.blade_row_results_at_design_point, *blade_row_results})
            Traupel_loss_analysis_results = \
                dict.fromkeys({*turbine.loss_model_results_at_design_point, *Traupel_loss_analysis_results})
            # Store imposed conditions and failure flag.
            analysis_results.update(imposed_analysis_results, converged=False, failure_reason=failure_reason)

        # Return everything
        return analysis_results, blade_row_results, Traupel_loss_analysis_results

    def __solve_solution_branch(self, solution_branch, initial_solution, known_analysis_results,
                                turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel,
                                solution_scales, solution_bounds):
        """Solve a flow through turbine for a fixed solution branch from the initial estimates. Numerical solver uses
         relaxed Aitken iterations, with SciPy least_squares as fallback. least_squares uses the best Aitken iteration
          as a starting point.

        :param str solution_branch: Fixed branch code: USUR, CSUR, CSCR or USCR. U means unchoked, C means choked,
         S means stator and R means rotor.
        :param numpy.ndarray initial_solution: Estimates of p_1 (Pa), delta_s_stator, delta_s_rotor and
         delta_s_rotor_additional (J/(kg K)) used to start the solve.
        :param dict known_analysis_results: Known boundary conditions and turbine properties passed to
         __calculate_new_state. A fresh copy is used for each trial state.
        :param Turbine1D turbine: Turbine object with fixed geometry and stored on-design sizing results.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param TraupelLossModel loss_model: Loss model used to calculate the three entropy rises.
        :param numpy.ndarray solution_scales: Positive pressure and entropy scales used to rank Aitken estimates,
         calculate relaxation and scale least_squares steps.
        :param tuple solution_bounds: Lower and upper bounds for p_1 and the three entropy rises, in Pa and
         J/(kg K), respectively.

        :return: Converged p_1 and three entropy rises for the selected branch.
        :rtype: numpy.ndarray
        """

        # Retrieve the imposed inlet total pressure.
        p_t0 = known_analysis_results["p_t0"]

        # Create variables to hold the best solution found by Aitken and the best normalized residual norm. They are
        # initialized with initial solution and infinite residual norm (such that it can be overwritten by the
        # first new solution)
        best_Aitken_solution, best_scaled_residual_norm = initial_solution.copy(), np.inf

        # Define a function that calculates a new solution estimate for an initial one given and at the same time
        # saves the best found solution so far
        def calculate_new_solution(solution_estimate):
            nonlocal best_Aitken_solution, best_scaled_residual_norm
            # Get bew solution and calculate its normalised residual norm
            calculated_solution = \
                np.asarray(self.__calculate_new_state(solution_estimate, known_analysis_results.copy(), turbine,
                                                      gas, loss_model, solution_branch)[0])
            scaled_residual_norm = np.max(np.abs(np.divide(
                np.subtract(calculated_solution, solution_estimate), solution_scales)))
            # Check whether this residual is finite and is smaller than the best residual already evaluated.
            # If so, retain that new estimate in case of fallback from Aitken iterations to least_squares.
            if np.isfinite(scaled_residual_norm) and scaled_residual_norm < best_scaled_residual_norm:
                best_Aitken_solution = np.array(solution_estimate, copy=True)
                best_scaled_residual_norm = scaled_residual_norm
            return calculated_solution

        # Try bounded relaxed Aitken with the relaxation factors, dimensional tolerance and iteration limit
        # used for the entropy solve in Turbine1D. x_scale affects relaxation, not the residual tolerance.
        try:
            solution = \
                solve_with_relaxed_aitken(calculate_new_solution, initial_solution.copy(), initial_relaxation=0.3,
                                          min_relaxation=0.05, max_relaxation=3., bounds=solution_bounds,
                                          x_scale=solution_scales, xtol=1e-3, maxiter=300)

        # If Aitken fails, try least_squares with the same bounds and variable scales.
        except (ValueError, RuntimeError, ArithmeticError):
            # Define a function that returns dimensional residuals (calculated minus assumed pressure and entropy
            # rises)
            def calculate_solution_residual(solution_estimate):
                return np.subtract(calculate_new_solution(solution_estimate), solution_estimate)
            # Use Turbine1D's dogbox settings. Start from the best Aitken estimate.
            solution_result = least_squares(
                calculate_solution_residual, best_Aitken_solution, bounds=solution_bounds,
                method="dogbox", jac="2-point", x_scale=solution_scales,
                loss="linear", tr_solver="exact", diff_step=1e-4,
                xtol=1e-5, ftol=None, gtol=1e-5, max_nfev=300, verbose=0)
            # Check the least-squares success flag before accepting its solution, as in Turbine1D.
            if not solution_result.success:
                raise RuntimeError("Numerical solve for the inter-row pressure and entropy rises did not converge.")
            solution = solution_result.x

        # Check that either solver returned a finite pressure within its allowed range and nonnegative
        # entropy rises. Failure here ensures that solution branch is not validated based on faulty
        # results. It also ensures that another solution branch is not tried out.
        if (not np.all(np.isfinite(solution)) or np.less_equal(solution[0], 0) or np.greater(solution[0], p_t0)
                or np.any(np.less(solution[1:], 0))):
            raise RuntimeError("Numerical solve for the inter-row pressure and entropy rises returned nonfinite"
                               " values, an invalid pressure or negative entropy rises.")

        # Confirm that each dimensional residual is below 1e-3, as least_squares only performs convergence check
        solution_residual = np.subtract(calculate_new_solution(solution), solution)
        if (not np.all(np.isfinite(solution_residual))
                or np.any(np.greater_equal(np.abs(solution_residual), 1e-3))):
            raise RuntimeError("Numerical solve for the inter-row pressure and entropy rises has invalid or"
                               f" excessive residuals: {solution_residual}; each absolute value must be below"
                               " 1e-3 Pa for pressure and 1e-3 J/(kg K) for entropy.")

        # After all checks are passed, return the solution
        return solution

    def __check_solution_branch(self, solution_branch, analysis_results, blade_row_results,
                                Traupel_loss_analysis_results, initial_solution, known_analysis_results,
                                turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel,
                                solution_scales, solution_bounds):
        """Check converged solution branch. If its assumptions are not validated, solve untried branches until one
         passes or all are exhausted.

        :param str solution_branch: Branch code of the converged solution: USUR, CSUR, CSCR or USCR. U means
         unchoked, C means choked, S means stator and R means rotor.
        :param dict analysis_results: Converged turbine flow results for the current solution_branch.
        :param dict blade_row_results: Rotor blade-row results without additional rotor losses for the same branch.
        :param dict Traupel_loss_analysis_results: Traupel loss results for the same branch.
        :param numpy.ndarray initial_solution: Original starting estimates of p_1 (Pa), delta_s_stator, delta_s_rotor and
         delta_s_rotor_additional (J/(kg K)). Every untried branch starts from this array.
        :param dict known_analysis_results: Known boundary conditions, C_rotor and rotor throat entropy fraction passed
         to the branch checks and numerical solves.
        :param Turbine1D turbine: Turbine object with throat area, stator nozzle exit area and stored
         on-design sizing results.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param TraupelLossModel loss_model: Loss model passed to the numerical solve for each untried branch.
        :param numpy.ndarray solution_scales: Positive pressure and entropy scales passed to
         __solve_solution_branch for relaxation, ranking Aitken estimates and least_squares step scaling.
        :param tuple solution_bounds: Lower and upper bounds for p_1 and the three entropy rises, in Pa and
         J/(kg K), respectively, passed to every branch solve.

        :return: Accepted branch, analysis, blade-row and loss results, and failure reason or None.
        :rtype: tuple[str, dict, dict, dict, str or None]
        """

        # Retrieve the imposed conditions and rotor throat area correction.
        p_t0, t_t0 = known_analysis_results["p_t0"], known_analysis_results["T_t0"]
        C_rotor = known_analysis_results["C_rotor"]
        entropy_fraction_at_rotor_throat = known_analysis_results["entropy_fraction_at_rotor_throat"]

        # Calculate critical backpressure at which choked stator will unchoke. It is assumed that flow through stator
        # is isentropic.
        stator_exit_area_ratio = turbine.A_exit_stator / turbine.A_throat_stator
        M_cr_exit_stator = \
            toms748(lambda M: isentropic_area_ratio(M, gas.gamma)-stator_exit_area_ratio, 1e-12, 1.)
        p_cr_exit_stator = \
            p_t0 * (1 + (gas.gamma - 1) * M_cr_exit_stator**2 / 2)**(-gas.gamma / (gas.gamma - 1))

        # Calculate the critical massflow parameter used in choked massflow equation for both stator and rotor.
        critical_massflow_parameter = np.sqrt(gas.gamma / gas.R) * (2 / (gas.gamma + 1))**(
            (gas.gamma + 1) / (2 * (gas.gamma - 1)))

        # Create a set with tried solution branches
        tried_solution_branches = set()

        # Start a check-solve loop, which checks each converged branch before solving another one. If solution branch
        # is validated, the loop break is performed.
        while True:
            # Add already solved solution to a set of tried out branches.
            tried_solution_branches.add(solution_branch)

            # Calculate choked stator massflow with the assumption of isentropic flow.
            mdot_ch_stator = turbine.A_throat_stator * p_t0 / np.sqrt(t_t0) * critical_massflow_parameter
            # Select a choked stator if p_1 is below p_cr_exit_stator or if the massflow through unchoked
            # stator in the converged solution is higher than mdot_ch_stator
            stator_choked = (analysis_results["p_1"] <= p_cr_exit_stator
                or (solution_branch[0] == "U" and analysis_results["mdot_total"] >= mdot_ch_stator))

            # Calculate choked rotor massflow from its relative inlet total state. This calculation can take into
            # account entropy rise up to the throat through entropy_fraction_at_rotor_throat. If it is zero, it is
            # equal to the assumption of isentropic flow.
            T_tr1 = analysis_results["T_1"] + analysis_results["w_1"]**2 / (2 * gas.Cp)
            p_tr1 = analysis_results["p_1"] * (T_tr1 / analysis_results["T_1"])**(gas.Cp / gas.R)
            mdot_ch_rotor = ((1 - C_rotor) * turbine.A_throat_rotor * p_tr1 / np.sqrt(T_tr1)
                * np.exp(-entropy_fraction_at_rotor_throat * analysis_results["delta_s_rotor"] / gas.R)
                * critical_massflow_parameter)
            # Choose choked rotor if the massflow through it is higher or equal to mdot_ch_rotor
            rotor_choked = analysis_results["mdot_total"] >= mdot_ch_rotor

            # Change the solution branch for the stator first if stator or both blade rows assumptions are violated.
            if stator_choked != (solution_branch[0] == "C"):
                next_solution_branch = ("C" if stator_choked else "U")+"S"+solution_branch[2:]
            # Otherwise, change the branch only for the rotor if its assumption is violated.
            elif rotor_choked != (solution_branch[2] == "C"):
                next_solution_branch = solution_branch[:2]+("C" if rotor_choked else "U")+"R"
            # If none of the assumptions of the current solution branch are not violated, the check is positive.
            # The loop break is done and no further solution branch is evaluated.
            else:
                break

            # Never retry a previous combination. If next solution branch is in tried out branches, select an untried
            # adjacent combination, or the last remaining combination when no adjacent one remains.
            if next_solution_branch in tried_solution_branches:
                # Collect every branch code that is absent from tried_solution_branches, keeping the tuple order.
                # Each code in remaining_solution_branches still needs its own numerical solve and branch check.
                remaining_solution_branches = [branch for branch in ("USUR", "CSUR", "CSCR", "USCR")
                                               if branch not in tried_solution_branches]
                # Stop if all four combinations have been tried and none has passed its branch checks. In such case,
                # remaining_solution_branches is an empty list and is False. __check_solution_branch is then exited and
                # all anaysis results are returned together with a failure reason.
                if not remaining_solution_branches:
                    failure_reason = "no physically feasible solution found for all combinations"
                    return (solution_branch, analysis_results, blade_row_results,
                            Traupel_loss_analysis_results, failure_reason)
                # If there are sitll solution branches remaining, compare each untried branch with the currently solved
                # solution_branch. Keep candidates that change the choking state of exactly one blade row. Index 0
                # stores the stator state, and index 2 stores the rotor state. Each != comparison returns True if that
                # row changes, or False if it stays the same. sum(...) counts True as 1 and False as 0, giving the
                # number of changed blade rows. The condition == 1 includes the candidate branch into
                # adjacent_solution_branches only when exactly one row changes. Such a candidate is called adjacent
                # because it can be reached by changing one row's state. For example, from CSUR, both USUR and
                # CSCR change one row, while USCR changes both.
                adjacent_solution_branches = [branch for branch in remaining_solution_branches
                    if sum(branch[index] != solution_branch[index] for index in (0, 2)) == 1]
                # Use adjacent_solution_branches if it is nonempty; otherwise, 'or' selects
                # remaining_solution_branches (which must be nonempty since 'not remaining_solution_branches' is False).
                # At this point, only one solution branch remains in ether list, so the first entry is selected.
                next_solution_branch = (adjacent_solution_branches or remaining_solution_branches)[0]

            # Solve the new branch from the original initial solution. Propagate numerical failures so
            # the existing failure handler in analyse_turbine stops the operating point analysis without trying another
            # solution branch. First, set solution branch to the selected one.
            solution_branch = next_solution_branch
            # Get the solution for this branch
            solution = \
                self.__solve_solution_branch(solution_branch, initial_solution, known_analysis_results, turbine, gas,
                                             loss_model, solution_scales, solution_bounds)
            # Get remaining results
            _, analysis_results, blade_row_results, Traupel_loss_analysis_results = \
                self.__calculate_new_state(solution, known_analysis_results.copy(), turbine, gas, loss_model,
                                           solution_branch)
            # Continue the check-solve loop

        # If the loop is stoped, return the accepted branch and its own result dictionaries. Failure reason is None.
        return solution_branch, analysis_results, blade_row_results, Traupel_loss_analysis_results, None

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

        # In case the branch with unchoked stator is chosen, calculate it from the state at station 1.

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

    def __check_turbine_starting(self, turbine: Turbine1D, gas: IdealGas, analysis_results,
                                 LE_correction_for_starting=None):
        """A method to check supersonic rotor starting and return its analysis results.

        :param Turbine1D turbine: Turbine object with fixed rotor geometry and stored LE correction choice.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param dict analysis_results: Converged turbine flow results used as inputs.
        :param bool or None LE_correction_for_starting: LE correction choice, or None to use the stored choice.
        :return: Starting diagnostics in starting_analysis_results; input flow results are unchanged.
        :rtype: dict
        """

        # Create a separate dictionary for the starting analysis results.
        starting_analysis_results = dict(started_turbine=None, M_r1_max_start=None,
            M_r1_ref_start=None, M_rotor_upper_surface=None, M_rotor_lower_surface=None,
            starting_analysis_message=None)

        # Use the LE choice stored during on-design sizing unless an explicit override was supplied.
        # It determines the mass flow supplied to the reduced-vortex calculation to reconstruct the rotor’s surface
        # Mach numbers and the inlet Mach compared with starting analysis results. This ensures that the same starting
        # analysis return the same results at on-desing point as during Turbine1D sizing.
        apply_LE_correction = (bool(turbine.LE_correction_for_starting) if LE_correction_for_starting is None
                               else bool(LE_correction_for_starting))
        
        # Try to perform starting analysis
        try:
            # Calculate rotor inlet total conditions in the relative frame. These are an input to the reduced
            # vortex estimate of the upper- and lower-surface Mach numbers.
            T_tr1 = analysis_results["T_1"] + analysis_results["w_1"]**2 / (2 * gas.Cp)
            p_tr1 = analysis_results["p_1"] * (T_tr1 / analysis_results["T_1"])**(gas.Cp / gas.R)
            # Obtain estimates of rotor surface Mach numbers. These are approximations that do not take flow incidence
            # into account.
            M_rotor_upper_surface, M_rotor_lower_surface = \
                self.__calculate_surface_Mach(turbine, gas, p_tr1, T_tr1, analysis_results["mdot_total"],
                                              apply_LE_correction)
            # If the finite-thickness LE correction is not applied, pass M_r1 directly to starting analysis.
            M_r1_ref_start = analysis_results["M_r1"]
            # Otherwise, apply the finite-thickness LE correction.
            if apply_LE_correction:
                M_r1_ref_start, _ = calculate_leading_edge_entry_conditions(
                    inlet_relative_flow_mach=M_r1_ref_start,
                    inlet_relative_flow_angle=np.degrees(analysis_results["beta_1"]),
                    leading_edge_thickness_over_total_pitch=turbine.t_LE_rotor/turbine.p_rotor,
                    gamma=gas.gamma)
            # Compare the selected inlet reference Mach number with the starting limit.
            rotor_starting_results = calculate_starting_limit(
                M_r1_ref_start, M_rotor_lower_surface, M_rotor_upper_surface, gas.gamma)
            # Store the flag whether the rotor is started and the maximum Mach number. A normal shock is not applied in
            # the meanline flow analysis. The flag simply indicatec whether the turbine can be unstarted at given
            # operating point.
            starting_analysis_results.update(started_turbine=bool(rotor_starting_results.starts_supersonically),
                M_r1_max_start=rotor_starting_results.maximum_starting_inlet_relative_flow_mach,
                M_r1_ref_start=M_r1_ref_start,
                M_rotor_upper_surface=M_rotor_upper_surface, M_rotor_lower_surface=M_rotor_lower_surface)
            
        # If the starting analysis fails, catch an error and place it in starting_analysis_results. All other results
        # there remain None
        except (ValueError, RuntimeError, ArithmeticError) as starting_calculation_error:
            starting_analysis_results["starting_analysis_message"] = str(starting_calculation_error)

        # Return the starting analysis results.
        return starting_analysis_results

    def __calculate_surface_Mach(self, turbine: Turbine1D, gas: IdealGas, p_tr1, T_tr1, mdot, LE_correction):
        """A method to find surface Mach numbers of the rotor blade at off-design point. This method uses the same
         vortex model as MOC blade shaping for supersonic rotor. It calculates vortex strength between rotor blades and
          derives surface Mach numbers from it. """
        M_rotor_upper_surface, M_rotor_lower_surface = ...
        return M_rotor_upper_surface, M_rotor_lower_surface

    def sweep_over_Tt0_PR_RPM(self, turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel,
                              p_downstream, starting_limit_calculations, LE_correction_for_starting=None,
                              no_threads=None):
        """A method to sweep over given ranges of inlet total temperature, PR and RPM to obtain off-design point
         analysis results at each combination of these variables."""

        # Create a meshgrid of t_0, PR and RPM combinations

        # The process of sweeping over the operating points is as follows. For the first t_t0,
        # the process starts at PR and RPM closest to design point. After solving for this point, two threads start
        # then sweeping along PR for that RPM curve and solving these operating points - one thread increases PR and
        # another decreases PR. Two more threads start working up and down RPM values for that initial PR value.
        # Once, these anchor points on new RPM curves are solved, two new threads start working up and down PR values
        # like for initial RPM curve. For the initial operating point, on-design point values are
        # used as initial solution. Then, for the next operating points, solution for the closest PR values
        # at the same RPM is used as initial solution. If there is no such converged solution, solution for closest
        # PR value at the closest RPM is used instead as initial solution. To help convergence, if the solution for the
        # next operating point fails, the PR or RPM step is halved up to 8 times. The next operating point is then
        # reached with smaller steps, through intermediate solutions, which can be used as initial values for the next
        # points. These intermediate points are not stored in the sweep results. After sweep results are obtained for
        # the first t_t0, algorithm repeats the whole procedure for another t_t0, and so on.

        # Iterate over operating points.

        # Assemble sweep results

        # To solve previously unconverged points, another sweep is performed. For given t_t0, this sweep iterates over
        # the boundary of unconverged region and uses closest converged solution as initial solution. After resolving
        # this boundary, the sweep uses it as initial solution for another set of unconverged points and so on, until
        # all unconverged points were swept over again. Multithreading is again used. After this sweep is performed for
        # the first t_t0, it is again performed for another t_t0, and so on.

        self.sweep_results = ...

    def plot_turbine_map(self, sweep_results, eta_type, plot_unstarted_regions, plot_choked_rotor, plot_choked_stator,
                         plot_unchoked_stator):
        """A method to plot corrected massflow, power and efficiency against PR from stored or given sweep results."""
        ...
