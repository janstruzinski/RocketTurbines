from .IdealGas import IdealGas
from .Turbine1D import Turbine1D
from .TraupelLossModel import TraupelLossModel
from .RelaxedAitken import solve_with_relaxed_aitken
from .RelaxedNewton import solve_with_relaxed_newton
import os
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
from threading import Lock, local
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.integrate import quad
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
                        t_t0, p_downstream, RPM, starting_limit_check, LE_correction_for_starting=None,
                        entropy_fraction_at_rotor_throat=0, turbine_type=None):
        """A method to analyse turbine at off-design operation point. It solves for inter-row pressure and the three
         entropy rises for given total inlet conditions, RPM and static downstream pressure. The method selects the
         correct solution branch where throat geometry is available. Omitted throat areas retain the on-design choking
         assumptions for each blade row.

        :param Turbine1D turbine: Turbine1D object with fixed geometry and angle attributes. Throat areas may be
         omitted as described under turbine_type; design results are optional with an explicit turbine_type and
          initial_solution.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param TraupelLossModel loss_model: Loss model used by __calculate_new_state.
        :param array_like initial_solution: Estimates of p_1 (Pa), delta_s_stator, delta_s_rotor and
         delta_s_rotor_additional (J/(kg K)), or None to use the on-design sizing results.
        :param float p_t0: Inlet total pressure, Pa.
        :param float t_t0: Inlet total temperature, K.
        :param float p_downstream: Outlet static pressure p_2, Pa.
        :param float RPM: Rotor speed in rotations per minute, 1/min.
        :param bool starting_limit_check: Boolean whether supersonic rotor starting check is performed.
        :param bool or None LE_correction_for_starting: Boolean whether LE correction should be applied for rotor
         starting check. Default None uses the same choice as stored in passed Turbine1D object.
        :param float entropy_fraction_at_rotor_throat: Fraction of aerodynamic rotor entropy at its throat, [0, 1].
         By default, zero, which means choking check is done for inviscid case.
        :param str or None turbine_type: "subsonic" or "supersonic_impulse" is used when design M_s1 is unavailable.
         Available design M_s1 takes precedence and turbine_type is ignored in that case. Subsonic turbines may
          omit both throat areas and skip solution branch checks; supersonic impulse turbines may omit only the rotor
           throat and retain solution branch checks for stator.
        :return: Analysis, blade-row and Traupel loss result dictionaries. Failed points retain only imposed
         T_t0, p_t0, p_2, RPM and the converged/failure_reason flags; other entries are None.
        :rtype: tuple[dict, dict, dict]
        :raises ValueError: If boundary conditions, turbine type, throat configuration, throat entropy fraction
         or initial solution are invalid.
        """

        # Off-design analysis logic diagram:
        #  TurbineMap.analyse_turbine
        #    |
        #    +--> Validate imposed conditions, throat entropy fraction and initial_solution
        #    |      Invalid input --> raise ValueError before the numerical solve
        #    |      initial_solution=None --> use the stored on-design solution
        #    |      x = [p_1, delta_s_stator, delta_s_rotor, delta_s_rotor_additional]
        #    |      Prepare solution scales, bounds and result dictionaries
        #    |
        #    +--> Select initial_solution_branch from the stored on-design M_s1, or turbine_type if unavailable
        #    |      Supersonic impulse --> CSUR; subsonic --> USUR
        #    |      C/U = choked/unchoked; S/R = stator/rotor
        #    |
        #    +--> __solve_solution_branch(initial_solution_branch, initial_solution, ...)
        #    |      |
        #    |      +--> FIXED-BRANCH ITERATIONS ---------------------------------------------+
        #    |      |      calculate_new_solution(x)                                         |
        #    |      |        |                                                              |
        #    |      |        v                                                              |
        #    |      |      __calculate_new_state(x, ..., solution_branch)                    |
        #    |      |        +--> Stator state from p_1 and trial delta_s_stator             |
        #    |      |        +--> Shared mdot and stator outlet angle from its assumed branch |
        #    |      |        +--> Rotor inlet velocity triangle and relative total temperature|
        #    |      |        +--> Rotor outlet and updated p_1 from its assumed branch       |
        #    |      |        +--> Turbine1D._calculate_inlet_velocity                        |
        #    |      |        +--> Turbine1D.__calculate_blade_rows_outlet_velocities          |
        #    |      |        +--> Turbine1D.__calculate_blade_row_flow_state                  |
        #    |      |        +--> TraupelLossModel.calculate_entropy_increase                |
        #    |      |        |      Return three updated entropy rises and loss results      |
        #    |      |        +--> Correct mixed-out whirl sign and reevaluate losses if needed|
        #    |      |        +--> Return F(x), analysis_results, blade_row_results,            |
        #    |      |                   loss_model_results                                 |
        #    |      |        |                                                              |
        #    |      |        v                                                              |
        #    |      |      Fixed-point update F(x); residual for fallback solvers = F(x)-x ---+
        #    |      |
        #    |      +--> solve_with_relaxed_aitken from initial_solution
        #    |      |      Failure or rejected result --> least_squares (dogbox) from best Aitken estimate
        #    |      |      Failure or rejected result --> solve_with_relaxed_newton from initial_solution
        #    |      |      check_solution validates bounds, finite values and residuals after each solver
        #    |      |      All solvers fail --> operating-point failure handler below
        #    |      +--> Return converged solution vector x
        #    |
        #    +--> __calculate_new_state(solution, ...) --> flow, blade-row and loss result dictionaries
        #    +--> Set C_rotor: supersonic rotor throat present --> calculate_starting_flow_reduction; otherwise zero
        #    |
        #    +--> __check_solution_branch ----------------------------------------------------+
        #    |      Skip checks for subsonic geometry with both throats omitted              |
        #    |      Otherwise check the stator and, when its throat is supplied, the rotor    |
        #    |        +--> Stator: critical back pressure and choked massflow                 |
        #    |        +--> Rotor: choked massflow with C_rotor and throat entropy fraction    |
        #    |      Assumptions satisfied?                                                   |
        #    |        +--> Yes: return accepted branch, three result dictionaries, None       |
        #    |        +--> No: select an untried branch; change stator first if both disagree |
        #    |               Solve/check the unchoked rotor first for each stator branch     |
        #    |               __solve_solution_branch from the SAME original initial_solution |
        #    |                 --> __calculate_new_state --> repeat choking checks -----------+
        #    |      Numerical failure --> stop this operating point immediately
        #    |      All combinations rejected --> return failure_reason; no combination is retried
        #    |
        #    +--> Accepted branch: calculate shaft power and isentropic/polytropic efficiencies
        #    +--> Supersonic geometry AND starting_limit_check AND M_r1 > 1?
        #    |      +--> Yes: __check_turbine_starting
        #    |      |           +--> __calculate_surface_Mach --> upper/lower surface Mach numbers
        #    |      |           +--> calculate_leading_edge_entry_conditions if LE correction is selected
        #    |      |           +--> calculate_starting_limit --> starting-limit result
        #    |      |           +--> Return starting_analysis_results with flag, limit and surface Mach numbers
        #    |      |           Diagnostic failure --> None fields and starting_analysis_message
        #    |      +--> No: starting fields remain None
        #    |      Starting diagnostics leave the converged meanline flow unchanged
        #    +--> Store converged=True, branch flags, corrected massflow and pressure ratios
        #    |
        #    +--> Operating-point failure handler (numerical failure or rejected branch combinations)
        #    |      Set calculated entries in all three result dictionaries to None
        #    |      Retain imposed conditions, converged=False and failure_reason
        #    |
        #    +--> Return (analysis_results, blade_row_results, loss_model_results)
        #           The same tuple structure is returned for converged and handled failed operating points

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
        design_M_s1 = design_analysis_results["M_s1"]
        # Use the stored on-design M_s1 whenever it is available, ignoring any supplied turbine_type.
        if design_M_s1 is not None:
            supersonic_turbine = float(design_M_s1) > 1
        # Use the explicit turbine_type only when design_M_s1 is unavailable.
        elif isinstance(turbine_type, str) and turbine_type in ("subsonic", "supersonic_impulse"):
            supersonic_turbine = turbine_type == "supersonic_impulse"
        # Require turbine_type when the design results cannot determine whether the turbine is supersonic.
        elif turbine_type is None:
            raise ValueError("turbine_type is required when the design M_s1 is unavailable.")
        # Reject unsupported turbine_type values only when the design results cannot supply the type.
        else:
            raise ValueError('turbine_type must be None, "subsonic" or "supersonic_impulse".')

        # Skip choking checks only for a subsonic turbine with both throat areas set to None.
        check_solution_branches = not (not supersonic_turbine and turbine.A_throat_stator is None
                                       and turbine.A_throat_rotor is None)
        # Validate the areas needed by __check_solution_branch when choking checks are enabled.
        if check_solution_branches:
            # For a subsonic turbine, require A_throat_stator and A_throat_rotor to be supplied together.
            if not supersonic_turbine and (turbine.A_throat_stator is None or turbine.A_throat_rotor is None):
                raise ValueError("Subsonic turbines require both throat areas, or both must be None.")
            # Part below is executed if turbine is subsonic and has both throat areas or if turbine is supersonic and
            # has stator throat area
            # Always include the stator throat and nozzle exit areas in required_areas for choking checks.
            required_areas = ["A_throat_stator", "A_exit_stator"]
            # Include A_throat_rotor in required_areas when its value is supplied.
            if turbine.A_throat_rotor is not None:
                required_areas.append("A_throat_rotor")
            # Read each area named in required_areas from turbine and check its value.
            for name in required_areas:
                area = getattr(turbine, name)
                # Reject missing, nonfinite or nonpositive areas before calculating choking conditions.
                if area is None or not np.isfinite(area) or area <= 0:
                    raise ValueError(f"{name} must be finite and positive for choking checks.")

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
        loss_model_results = dict.fromkeys(turbine.loss_model_results_at_design_point)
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

        # Start with the on-design choking assumptions selected by the explicit or inferred turbine type.
        initial_solution_branch = "CSUR" if supersonic_turbine else "USUR"

        # Try to obtain the solution
        try:
            # First do this for an initial branch
            solution = \
                self.__solve_solution_branch(initial_solution_branch, initial_solution, known_analysis_results, turbine,
                                             gas, loss_model, solution_scales, solution_bounds)
            # Obtain the remaining analysis results
            _, analysis_results, blade_row_results, loss_model_results = \
                self.__calculate_new_state(solution, known_analysis_results.copy(), turbine, gas, loss_model,
                                           initial_solution_branch)

            # Obtain rotor throat area correction factor. For subsonic turbine, it is zero.
            C_rotor = 0.
            # For supersonic turbine, it can be obtained from SupersonicTurbineBlading library based on gamma and
            # radius ratio of rotor blade upper and lower surfaces. An omitted rotor throat keeps C_rotor=0.
            if supersonic_turbine and turbine.A_throat_rotor is not None:
                rotor_surface_radius_ratio = turbine.rotor_R_ratio
                C_rotor = calculate_starting_flow_reduction(rotor_surface_radius_ratio, gas.gamma)
            # Pass this correction to analysis_results. It will be used for all checks of solution branches from now on.
            known_analysis_results["C_rotor"] = C_rotor
            analysis_results["C_rotor"] = C_rotor

            # Perform solution branch check. Start from the already converged solution for the assumed branch.
            # If assumed solution branch does not pass a check, the function below retries the solution with
            # another branch selected. If any calculation fails to converge or none of the branches is positively
            # checked, a failure flag is produced.
            solution_branch = initial_solution_branch
            if check_solution_branches:
                solution_branch, analysis_results, blade_row_results, loss_model_results, failure_reason = \
                    self.__check_solution_branch(initial_solution_branch, analysis_results, blade_row_results,
                                                 loss_model_results, initial_solution, known_analysis_results,
                                                 turbine, gas, loss_model, solution_scales, solution_bounds)
            # If failure occurs, raise an error
            if failure_reason is not None:
                raise RuntimeError(failure_reason)

            # In case of success, get turbine power and efficiencies. First calculate total enthalpy drop. This already
            # includes all the losses.
            delta_h_t = analysis_results["h_t0"]-analysis_results["h_t2"]
            # Sum all three entropy rises for the polytropic efficiencies, using the same definitions as Turbine1D.
            delta_s = sum(analysis_results[key] for key in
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
                eta_poly_tt=log_total_enthalpy_ratio / (log_total_enthalpy_ratio-delta_s / gas.Cp),
                eta_poly_ts=delta_h_t / ((analysis_results["h_t0"] - analysis_results["h_2"])*(
                    1 - delta_s / (gas.Cp * log_total_to_static_enthalpy_ratio))))

            # Create a dictionary to hold rotor starting analysis results
            starting_analysis_results = dict(started_turbine=None, M_r1_max_start=None,
                M_r1_ref_start=None, M_rotor_upper_surface=None, M_rotor_lower_surface=None,
                starting_analysis_message=None)
            # Check rotor starting only for supersonic geometry, if requested, and if supersonic rotor
            # inlet Mach is above 1. Otherwise, related fields in the analysis_results will be None.
            if supersonic_turbine and starting_limit_check and analysis_results["M_r1"] > 1:
                starting_analysis_results = self.__check_turbine_starting(
                    turbine, gas, analysis_results, LE_correction_for_starting)
            # Append the starting analysis results to the turbine analysis results.
            analysis_results.update(starting_analysis_results)

            # Calculate any other missing variables and update analysis results objects as well
            analysis_results.update(converged=True, failure_reason=None, solution_branch=solution_branch,
                stator_choked=solution_branch[0] == "C", rotor_choked=solution_branch[2] == "C", C_rotor=C_rotor,
                mdot_corrected=analysis_results["mdot_total"]*np.sqrt(t_t0/288.15)/(p_t0/101325.),
                p_t0_over_p_t2=p_t0/analysis_results["p_t2"], p_t0_over_p_2=p_t0/p_downstream,
                p_0_over_p_2=analysis_results["p_0"]/p_downstream)

        # It may happen that calculations above will return an error. In case of such failure, stop the calculations
        # and keep a specific failure reason if one was already assigned; otherwise identify the point as unconverged.
        # Do not solve another branch after failure, since determining if assumed branch is correct requires a converged
        # solution
        except (ValueError, RuntimeError, ArithmeticError):
            failure_reason = failure_reason or "unconverged solution"

        # In case of failure set all values in analysis_results, blade_row_results or loss_model_results
        # to None. The only exception are imposed values - t_t0, p_t0, p_2, RPM and failure flag. To do so, check
        # whether any failure reason was recorded. Clear all calculated values in that case, including
        # values from an earlier attempted solution branch, while retaining the imposed conditions like RPM or
        # total inlet pressure, as well as failure flags.
        if failure_reason is not None:
            # Set all values in analysis results dictionaries to None
            analysis_results = dict.fromkeys({*design_analysis_results, *analysis_results,
                "solution_branch", "stator_choked", "rotor_choked", "C_rotor", "mdot_corrected",
                "p_t0_over_p_t2", "p_t0_over_p_2", "p_0_over_p_2", "started_turbine", "M_r1_max_start",
                "M_r1_ref_start", "M_rotor_upper_surface", "M_rotor_lower_surface", "starting_analysis_message"})
            blade_row_results = dict.fromkeys({*turbine.blade_row_results_at_design_point, *blade_row_results})
            loss_model_results = \
                dict.fromkeys({*turbine.loss_model_results_at_design_point, *loss_model_results})
            # Store imposed conditions and failure flag.
            analysis_results.update(imposed_analysis_results, converged=False, failure_reason=failure_reason)

        # Return everything
        return analysis_results, blade_row_results, loss_model_results

    def __solve_solution_branch(self, solution_branch, initial_solution, known_analysis_results,
                                turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel,
                                solution_scales, solution_bounds):
        """Solve a flow through turbine for a fixed solution branch from the initial estimates. Numerical solver uses
         relaxed Aitken iterations, with SciPy least_squares as fallback. least_squares uses the best Aitken iteration
          as a starting point. If it also fails, relaxed Newton starts from the original initial solution.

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

        # Define a short function that returns residuals (calculated minus assumed pressure and entropy
        # rises). least_squares and relaxed Newton fallback will use it.
        def calculate_solution_residual(solution_estimate):
            return np.subtract(calculate_new_solution(solution_estimate), solution_estimate)

        # Define a function that applies physical and residual checks to the solution given by a numerical solver. A failed
        # check triggers the fallback to the next solver. Failure of all solvers ensures that solution branch is
        # not validated based on faulty results. It also ensures that another solution branch is not tried out.
        def check_solution(solution):
            # Check that each solver returned a finite pressure within its allowed range and nonnegative
            # entropy rises.
            if (not np.all(np.isfinite(solution)) or np.less_equal(solution[0], 0) or np.greater(solution[0], p_t0)
                    or np.any(np.less(solution[1:], 0))):
                raise RuntimeError("Numerical solve for the inter-row pressure and entropy rises returned nonfinite"
                                   " values, an invalid pressure or negative entropy rises.")
            # Confirm that each dimensional residual is below 1e-3, as least_squares only performs convergence check
            solution_residual = calculate_solution_residual(solution)
            if (not np.all(np.isfinite(solution_residual))
                    or np.any(np.greater_equal(np.abs(solution_residual), 1e-3))):
                raise RuntimeError("Numerical solve for the inter-row pressure and entropy rises has invalid or"
                                   f" excessive residuals: {solution_residual}; each absolute value must be below"
                                   " 1e-3 Pa for pressure and 1e-3 J/(kg K) for entropy.")

        # Try bounded relaxed Aitken with the relaxation factors, dimensional tolerance and iteration limit
        # used for the entropy solve in Turbine1D. x_scale affects relaxation, not the residual tolerance.
        try:
            solution = \
                solve_with_relaxed_aitken(calculate_new_solution, initial_solution.copy(), initial_relaxation=0.3,
                                          min_relaxation=0.05, max_relaxation=3., bounds=solution_bounds,
                                          x_scale=solution_scales, xtol=1e-3, maxiter=300)
            check_solution(solution)

        # If Aitken fails, try least_squares with the same bounds and variable scales.
        except (ValueError, RuntimeError, ArithmeticError):
            try:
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
                check_solution(solution)

            # In the second fallback, use relaxed Newton from the original solution estimate. If analyse_turbine is
            # used with sweep_over_Tt0_PR_RPM, this allows the sweep's initial solution prediction and repair to
            # supply starting estimate independently of the preceding numerical iterations inside this method.
            # This avoids inheriting a best Aitken iterate lying very close to an infeasible velocity triangle.
            except (ValueError, RuntimeError, ArithmeticError):
                solution = solve_with_relaxed_newton(calculate_solution_residual, initial_solution, solution_scales,
                                                     solution_bounds, xtol=1e-3, maxiter=100)
                check_solution(solution)

        # After all checks are passed, return the solution
        return solution

    def __check_solution_branch(self, solution_branch, analysis_results, blade_row_results,
                                loss_model_results, initial_solution, known_analysis_results,
                                turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel,
                                solution_scales, solution_bounds):
        """Check converged solution branch. If its assumptions are not validated, solve untried branches until one
         passes or all are exhausted. For each stator branch, solve and check the unchoked rotor before selecting
          the choked rotor.

        :param str solution_branch: Branch code of the converged solution: USUR, CSUR, CSCR or USCR. U means
         unchoked, C means choked, S means stator and R means rotor.
        :param dict analysis_results: Converged turbine flow results for the current solution_branch.
        :param dict blade_row_results: Rotor blade-row results without additional rotor losses for the same branch.
        :param dict loss_model_results: Traupel loss results for the same branch.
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

        # Allow numerical uncertainty at the choking boundaries.
        branch_tolerance = 1e-5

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
        # Without a rotor throat, retain the unchoked rotor assumption for either stator state.
        available_solution_branches = (("USUR", "CSUR") if turbine.A_throat_rotor is None
                                       else ("USUR", "CSUR", "CSCR", "USCR"))

        # Start a check-solve loop, which checks each converged branch before solving another one. If solution branch
        # is validated, the loop break is performed.
        while True:
            # Add already solved solution to a set of tried out branches.
            tried_solution_branches.add(solution_branch)

            # Calculate choked stator massflow with the assumption of isentropic flow.
            mdot_ch_stator = turbine.A_throat_stator * p_t0 / np.sqrt(t_t0) * critical_massflow_parameter
            # Select a choked stator if p_1 is below p_cr_exit_stator within tolerance or if the massflow through
            # an unchoked stator exceeds its choked capacity by more than the tolerance.
            stator_choked = (analysis_results["p_1"] <= p_cr_exit_stator * (1 + branch_tolerance)
                or (solution_branch[0] == "U"
                    and analysis_results["mdot_total"] > mdot_ch_stator * (1 + branch_tolerance)))

            # Calculate choked rotor massflow from its relative inlet total state. This calculation can take into
            # account entropy rise up to the throat through entropy_fraction_at_rotor_throat. If it is zero, it is
            # equal to the assumption of isentropic flow.
            rotor_choked = False
            # If rotor throat area is available, run a check on it.
            if turbine.A_throat_rotor is not None:
                T_tr1 = analysis_results["T_1"] + analysis_results["w_1"]**2 / (2 * gas.Cp)
                p_tr1 = analysis_results["p_1"] * (T_tr1 / analysis_results["T_1"])**(gas.Cp / gas.R)
                mdot_ch_rotor = ((1 - C_rotor) * turbine.A_throat_rotor * p_tr1 / np.sqrt(T_tr1)
                    * np.exp(-entropy_fraction_at_rotor_throat * analysis_results["delta_s_rotor"] / gas.R)
                    * critical_massflow_parameter)
                # Choose a choked rotor if its massflow reaches the choked capacity within tolerance.
                rotor_choked = analysis_results["mdot_total"] >= mdot_ch_rotor * (1 - branch_tolerance)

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
                remaining_solution_branches = [branch for branch in available_solution_branches
                                               if branch not in tried_solution_branches]
                # Stop if all available combinations have been tried and none has passed its branch checks. In such case,
                # remaining_solution_branches is an empty list and is False. __check_solution_branch is then exited and
                # all anaysis results are returned together with a failure reason.
                if not remaining_solution_branches:
                    failure_reason = "no physically feasible solution found for all combinations"
                    return (solution_branch, analysis_results, blade_row_results,
                            loss_model_results, failure_reason)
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

            # Solve and check the unchoked rotor for the selected stator branch before trying its choked rotor.
            # Apply this order both when choking checks select the next branch and when avoiding an already tried branch.
            unchoked_rotor_solution_branch = next_solution_branch[:2]+"UR"
            if (next_solution_branch[2] == "C" and unchoked_rotor_solution_branch not in tried_solution_branches):
                next_solution_branch = unchoked_rotor_solution_branch

            # Solve the new branch from the original initial solution. Propagate numerical failures so
            # the existing failure handler in analyse_turbine stops the operating point analysis without trying another
            # solution branch. First, set solution branch to the selected one.
            solution_branch = next_solution_branch
            # Get the solution for this branch
            solution = \
                self.__solve_solution_branch(solution_branch, initial_solution, known_analysis_results, turbine, gas,
                                             loss_model, solution_scales, solution_bounds)
            # Get remaining results
            _, analysis_results, blade_row_results, loss_model_results = \
                self.__calculate_new_state(solution, known_analysis_results.copy(), turbine, gas, loss_model,
                                           solution_branch)
            # Continue the check-solve loop

        # If the loop is stoped, return the accepted branch and its own result dictionaries. Failure reason is None.
        return solution_branch, analysis_results, blade_row_results, loss_model_results, None

    def __calculate_new_state(self, initial_solution, analysis_results, turbine: Turbine1D, gas: IdealGas,
                              loss_model: TraupelLossModel, solution_branch):
        """A method to obtain new turbine state (p_1, delta_s_stator, delta_s_rotor, delta_s_rotor_additional) based on
         the initial estimate of these variables. At convergence, they should be equal. This function has several
          possible branches, as stator and rotor can be either choked or unchoked. In case the blade row is choked, its
           downstream flow angle follows from continuity equation. In case it is not choked, it follows from the stored
            blade angle.

        :param array_like initial_solution: Estimates of p_1 (Pa), delta_s_stator, delta_s_rotor and
         delta_s_rotor_additional (J/(kg K)).
        :param dict analysis_results: Known inlet total conditions, outlet static pressure, rotor speed,
         C_rotor and entropy_fraction_at_rotor_throat for this trial.
        :param Turbine1D turbine: Turbine object with fixed geometry and angle attributes.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param TraupelLossModel loss_model: Loss model used to calculate the three updated entropy rises.
        :param str solution_branch: Fixed branch code: USUR, CSUR, CSCR or USCR.
        :return: Updated solution vector, trial analysis results, blade-row results and Traupel loss results.
         The trial flow uses initial_solution; the returned vector is the next estimate for the numerical solver.
        :rtype: tuple[list, dict, dict, dict]
        :raises ValueError: If the trial entropy rises and pressures leave an infeasible temperature or velocity triangle.
        """

        # Unpack the input solution estimate; *_output variables hold the next solver estimate.
        p_1, delta_s_stator, delta_s_rotor, delta_s_rotor_additional =\
            initial_solution[0], initial_solution[1], initial_solution[2], initial_solution[3]

        # Retrieve the imposed conditions and fixed outlet angles. Use the admitted annulus area for continuity;
        # A_exit_stator describes the physical nozzle exit and is used only by the stator branch check.
        p_t0, T_t0, p_2 = analysis_results["p_t0"], analysis_results["T_t0"], analysis_results["p_2"]
        h_t0, u = gas.Cp * T_t0, analysis_results["u"]
        A_flow = turbine.admission_fraction * np.pi * (turbine.R_tip**2 - turbine.R_hub**2)
        design_analysis_results = turbine.analysis_results_at_design_point
        alpha_1_reference = turbine.alpha_1_metal
        beta_2_blade_reference = turbine.beta_2_metal
        critical_massflow_parameter = np.sqrt(gas.gamma / gas.R) * (2 / (gas.gamma + 1))**(
            (gas.gamma + 1) / (2 * (gas.gamma - 1)))

        # Now calculate state at station 1
        # Apply the assumed stator entropy rise between its inlet total state and p_1. Conservation of
        # total enthalpy then determines v_1.
        T_1 = T_t0 * np.exp((gas.R * np.log(p_1 / p_t0) + delta_s_stator) / gas.Cp)
        h_1 = gas.Cp * T_1
        rho_1 = gas.calculate_density(p_1, T_1)
        v_1_squared = 2 * (h_t0 - h_1)
        # Reject a trial state without positive available stator outlet kinetic energy, as in Turbine1D.
        if not np.isfinite(v_1_squared) or v_1_squared <= 0:
            raise ValueError("Stator pressure and entropy rise leave no finite, positive outlet speed.")
        v_1 = np.sqrt(v_1_squared)

        # Depending on solution_branch, use different formulas to calculate massflow through the nozzle.
        # In case the branch with choked stator is chosen, calculate it from the throat area.
        if solution_branch[0] == "C":
            mdot = turbine.A_throat_stator * p_t0 / np.sqrt(T_t0) * critical_massflow_parameter
        # In case the branch with unchoked stator is chosen, calculate it from the state at station 1.
        else:
            mdot = A_flow * rho_1 * v_1 * np.cos(alpha_1_reference)

        # Obtain alpha_1 from continuity. For an unchoked stator this recovers alpha_1_reference; for a choked
        # stator it allows the effective flow inter-row angle to change while carrying the throat massflow.
        v_1_axial = mdot / (A_flow * rho_1)
        v_1_tangential_squared = v_1_squared - v_1_axial**2
        roundoff_tolerance = 10 * np.finfo(float).eps * max(v_1_squared, v_1_axial**2)
        # Reject infinite v_1_tangential_squared or negative v_1_tangential_squared (but allow some roundoff tolerance
        # like done in Turbine1D so that value which is essentially zero is not rejected).
        if not np.isfinite(v_1_tangential_squared) or v_1_tangential_squared < -roundoff_tolerance:
            raise ValueError("Stator continuity requires an axial velocity greater than the outlet speed.")
        # Retrieve the magnitude of v_1_tangential with the correct sign, while avoiding error due to some small
        # roundoff.
        v_1_tangential = np.copysign(np.sqrt(max(0., v_1_tangential_squared)), alpha_1_reference)
        alpha_1 = np.atan2(v_1_tangential, v_1_axial)

        # Calculate rotor inlet state in relative reference frame
        w_1_tangential = v_1_tangential - u
        w_1 = np.hypot(v_1_axial, w_1_tangential)
        beta_1 = np.atan2(w_1_tangential, v_1_axial)
        T_tr1 = T_1 + w_1**2 / (2 * gas.Cp)

        # Calculate p_1_output if the solution branch with unchoked rotor is assumed
        # At the fixed beta_2_blade_reference, continuity gives w_2_blade = w_2_blade_over_T_2_blade*T_2_blade.
        # Substitute this into conservation of rothalpy at constant radius and solve the quadratic equation for
        # outlet temperature. Evaluate its positive root (while avoiding large subtraction error), then use the
        # nonisentropic expansion equation to calculate p_1_output.
        if solution_branch[2] == "U":
            w_2_blade_over_T_2_blade = mdot * gas.R / (A_flow * p_2 * np.cos(beta_2_blade_reference))
            T_2_blade_required = 2 * T_tr1 / (1 + np.sqrt(
                1 + 2 * w_2_blade_over_T_2_blade**2 * T_tr1 / gas.Cp))
            p_1_output = p_2 * (T_1 / T_2_blade_required)**(gas.Cp / gas.R) * np.exp(delta_s_rotor / gas.R)

        # Calculate p_1_output if the solution branch with choked rotor is assumed
        # Invert the choked massflow relation for relative inlet total pressure. Then obtain inlet static pressure, with
        # the assumption that only entropy_fraction_at_rotor_throat fraction of aerodynamic rotor entropy is generated
        # up to the throat; additional rotor losses are applied downstream of the blade row.
        else:
            p_tr1 = (mdot * np.sqrt(T_tr1) / ((1 - analysis_results["C_rotor"]) * turbine.A_throat_rotor
                * critical_massflow_parameter)
                * np.exp(analysis_results["entropy_fraction_at_rotor_throat"] * delta_s_rotor / gas.R))
            p_1_output = p_tr1 * (T_1 / T_tr1)**(gas.Cp / gas.R)

        # Calculate remaining results to update the rotor blade_row_results
        # Use p_1 to reconstruct the current blade-row outlet at p_2 with aerodynamic entropy alone.
        # The updated p_1_output above is used only in the returned solution vector.
        T_2_blade = T_1 * np.exp((gas.R * np.log(p_2 / p_1) + delta_s_rotor) / gas.Cp)

        # Calculate mixed out state at station 2 that includes additional rotor losses. Constant-radius rothalpy fixes
        # the mixed-out relative speed, and continuity fixes its axial component, as in the Turbine1D stage calculation.
        # From these, a tangential component can be calculated.
        T_2 = T_2_blade * np.exp(delta_s_rotor_additional / gas.Cp)
        h_2 = gas.Cp * T_2
        rho_2 = gas.calculate_density(p_2, T_2)
        w_2_squared = 2 * gas.Cp * (T_tr1 - T_2)
        v_ax = mdot / (A_flow * rho_2)
        w_2_tangential_squared = w_2_squared - v_ax**2
        # Reject an infeasible mixed-out velocity triangle while allowing for some roundoff error at zero relative
        # tangential velocity.
        roundoff_tolerance = 10 * np.finfo(float).eps * max(abs(w_2_squared), v_ax**2)
        if not np.isfinite(w_2_tangential_squared) or w_2_tangential_squared < -roundoff_tolerance:
            raise ValueError("Mixed-out continuity requires an axial velocity greater than the relative outlet speed.")
        # Use the stored mixed-out direction, or the metal outlet angle if no design flow angle is available.
        beta_2_reference = design_analysis_results["beta_2"]
        if beta_2_reference is None:
            beta_2_reference = turbine.beta_2_metal
        w_2_tangential = np.copysign(np.sqrt(max(0., w_2_tangential_squared)), beta_2_reference)
        w_2 = np.hypot(v_ax, w_2_tangential)
        v_2_tangential = u + w_2_tangential
        v_2 = np.hypot(v_ax, v_2_tangential)
        alpha_2 = np.atan2(v_2_tangential, v_ax)
        beta_2 = np.atan2(w_2_tangential, v_ax)
        h_t2 = h_2 + v_2**2 / 2

        # Calculate any other remaining variables and update analysis_results
        # Store the input entropies with their corresponding flow state. The updated entropies returned by the loss
        # model belong to the next solver estimate. Conservation of rothalpy also makes h_t0-h_t2 equal to u times
        # the change in absolute tangential velocity.
        delta_h_t = h_t0 - h_t2
        delta_s = delta_s_stator + delta_s_rotor + delta_s_rotor_additional
        h_1_ideal = h_1 * np.exp(-delta_s_stator / gas.Cp)
        h_2_ideal = h_2 * np.exp(-delta_s / gas.Cp)
        h_t2_ideal = h_t2 * np.exp(-delta_s / gas.Cp)
        # Express incidence in Traupel's convention relative to the zero-incidence inlet flow angle.
        incidence = turbine.beta_1_zero_incidence - beta_1
        analysis_results.update(gas=gas, loss_model=loss_model, mdot_total=mdot, h_t0=h_t0, h_t1=h_t0,
            p_1=p_1, T_1=T_1, h_1=h_1, rho_1=rho_1,
            p_t1=p_t0 * np.exp(-delta_s_stator / gas.R),
            v_1=v_1, w_1=w_1, theta_1=v_1_axial / u,
            T_2=T_2, h_2=h_2, rho_2=rho_2, h_t2=h_t2,
            p_t2=p_2 * (h_t2 / h_2)**(gas.Cp / gas.R),
            v_2=v_2, w_2=w_2, theta_2=v_ax/u, delta_h_t=delta_h_t,
            psi_tt=delta_h_t / u**2, psi_tt_ideal=(h_t0 - h_t2_ideal) / u**2,
            R_h_tt=(h_1 - h_2) / delta_h_t, R_h_tt_ideal=(h_1_ideal - h_2_ideal) / (h_t0 - h_t2_ideal),
            delta_s_stator=delta_s_stator, delta_s_rotor=delta_s_rotor,
            delta_s_rotor_additional=delta_s_rotor_additional,
            alpha_1=alpha_1, beta_1=beta_1, alpha_2=alpha_2, beta_2=beta_2,
            alpha_1_deg=np.degrees(alpha_1), beta_1_deg=np.degrees(beta_1),
            alpha_2_deg=np.degrees(alpha_2), beta_2_deg=np.degrees(beta_2),
            incidence=incidence, incidence_deg=np.degrees(incidence))

        # Reuse Turbine1D's station 0 calculation
        analysis_results = turbine._calculate_inlet_velocity(analysis_results)
        # Retain its current work coefficient if no on-design point reference exists.
        if design_analysis_results["psi_ss_ideal_design"] is not None:
            analysis_results["psi_ss_ideal_design"] = design_analysis_results["psi_ss_ideal_design"]
        analysis_results = turbine._Turbine1D__calculate_blade_rows_outlet_velocities(analysis_results)
        # Complete the aerodynamic blade-row results with the same reconstruction as used by Turbine1D. This uses
        # the trial station 1 and p_2, without additional rotor losses, and supplies the rotor blade row inputs to
        # Traupel loss model.
        blade_row_results = turbine._Turbine1D__calculate_blade_row_flow_state(analysis_results)
        analysis_results.update(zeta_stator_Denton=T_2*delta_s_stator/(h_t0-h_1),
            zeta_rotor_Denton=2*T_2*(delta_s_rotor+delta_s_rotor_additional)/analysis_results["w_2"]**2)

        # Create turbine_geometry dictionary by reading the stored geometry
        turbine_geometry = vars(turbine).copy()

        # Pass all dictionaries to Traupel loss model and obtain results from it
        delta_s_stator_output, delta_s_rotor_output, delta_s_rotor_additional_output, loss_model_results = \
            loss_model.calculate_entropy_increase(analysis_results, turbine_geometry, blade_row_results)

        # The mixed-out relative tangential velocity sign does not affect the enthalpy loss calculated by the Traupel
        # loss model, but it affects entropy increases calculated from them. Consequently, delta_h_loss_rotor_additional
        # obtained in loss_model_results will be used to select the mixed-out relative tangential velocity
        # sign using the work balance. At constant radius, h_t2-h_t2_blade = u*(w_2_tangential-w_2_tangential_blade).
        # Keeping the blade outlet angle sign could exclude the positive (mixed out flow) tangnetial
        # velocity solutions. w_2_tangential with correct sign will be then used to update the velocities and angles
        # and call calculate_entropy_increase again, which should return correct entropy increases. Other results from
        # Traupel loss model remain the same.
        w_2_tangential_blade = blade_row_results["w_2_blade"] * np.sin(blade_row_results["beta_2_blade"])
        w_2_tangential_required = (w_2_tangential_blade
            + loss_model_results["delta_h_loss_rotor_additional"] / u)
        # Check whether the work balance requires the opposite relative tangential direction. np.signbit returns
        # True for a negative sign, so unequal results mean w_2_tangential_required and w_2_tangential have
        # opposite signs. Require w_2_tangential_squared > 0 because reversing zero velocity has no effect.
        # If both conditions hold, select the other sign allowed by the same velocity triangle, then update the
        # absolute outlet state, work coefficients and entropy rises to use that direction.
        if np.signbit(w_2_tangential_required) != np.signbit(w_2_tangential) and w_2_tangential_squared > 0:
            # Reverse only the mixed-out whirl sign; temperature, density, axial velocity and relative speed stay
            # fixed by the input entropy and rothalpy. Update the absolute outlet state and its work coefficients.
            w_2_tangential = -w_2_tangential
            v_2_tangential = u + w_2_tangential
            v_2 = np.hypot(v_ax, v_2_tangential)
            alpha_2 = np.atan2(v_2_tangential, v_ax)
            beta_2 = np.atan2(w_2_tangential, v_ax)
            h_t2 = h_2 + v_2**2 / 2
            delta_h_t = h_t0 - h_t2
            h_t2_ideal = h_t2 * np.exp(-delta_s / gas.Cp)
            analysis_results.update(v_2=v_2, h_t2=h_t2, p_t2=p_2 * (h_t2 / h_2)**(gas.Cp / gas.R),
                alpha_2=alpha_2, beta_2=beta_2, alpha_2_deg=np.degrees(alpha_2), beta_2_deg=np.degrees(beta_2),
                delta_h_t=delta_h_t, psi_tt=delta_h_t / u**2, psi_tt_ideal=(h_t0 - h_t2_ideal) / u**2,
                R_h_tt=(h_1 - h_2) / delta_h_t, R_h_tt_ideal=(h_1_ideal - h_2_ideal) / (h_t0 - h_t2_ideal))
            analysis_results = turbine._Turbine1D__calculate_blade_rows_outlet_velocities(analysis_results)
            # Recalculate the entropy update with the selected absolute outlet kinetic energy. The aerodynamic
            # blade-row state and the additional work loss remain the same, but their conversion to entropy changes.
            delta_s_stator_output, delta_s_rotor_output, delta_s_rotor_additional_output, loss_model_results = \
                loss_model.calculate_entropy_increase(analysis_results, turbine_geometry, blade_row_results)

        # Assemble obtained solution
        solution = [p_1_output, delta_s_stator_output, delta_s_rotor_output, delta_s_rotor_additional_output]

        # Return solution and all dictionaries with results
        return solution, analysis_results, blade_row_results, loss_model_results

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
            if turbine.R_upper_surface is None or turbine.R_lower_surface is None:
                raise ValueError("Rotor surface radii are required for starting diagnostics. Switch off"
                                 " starting_limit_check")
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
          derives surface Mach numbers from it. It assumes that by the time the flow arrives in the vortex region of
           the blade, the impact of incidence is negligable.

        :param Turbine1D turbine: Turbine object with dimensional rotor surface radii, blade span, blade count,
         admission fraction, total pitch and leading-edge thickness.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param float p_tr1: Rotor inlet total pressure in the relative frame, Pa.
        :param float T_tr1: Rotor inlet total temperature in the relative frame, K.
        :param float mdot: Actual total turbine massflow, kg/s.
        :param bool LE_correction: Boolean whether the starting analysis uses the finite-thickness LE entry correction.
         Selects the effective massflow convention associated with that choice in on-design sizing.
        :return: Upper- and lower-surface relative Mach numbers, respectively.
        :rtype: tuple[float, float]
        :raises ValueError: If no fully supersonic vortex state carries the supplied effective massflow.
        """

        # This method will reconstruct a shock-free vortex on the rotor blade surface radii. The flow velocity velocity
        # is vortex_strength/R, and its temperature follows from the relative inlet total enthalpy. Isentropic pressure
        # then gives local density. Integratating rho*w over the radial section between the two rotor blade surfaces
        # allows to recover massflow per blade span. Comparing it to actual massflow then allows to obtain the
        # vortex_strength and derive Mach numbers at the rotor blade surfaces.

        # First obtain rotor blade surface radii
        R_upper, R_lower = turbine.R_upper_surface, turbine.R_lower_surface

        # Convert total turbine massflow to the effective massflow of one admitted passage. Without LE correction,
        # on-design sizing uses the upstream state directly over the open pitch, so retain (1-t_LE/p) multiplier for
        # off-design analysis as well. This correction affects only the vortex estimate. The actual turbine massflow is
        # unchanged.
        mdot_passage = mdot / (turbine.admission_fraction * turbine.no_blades_rotor)
        if not LE_correction:
            mdot_passage *= 1 - turbine.t_LE_rotor / turbine.p_rotor

        # Bound vortex_strength on the wholly supersonic vortex branch. At the lower bound the slower lower surface
        # flow is sonic. At the upper bound the faster upper surface flow approaches zero static temperature.
        sonic_velocity = np.sqrt(2 * gas.gamma * gas.R * T_tr1 / (gas.gamma + 1))
        vortex_strength_min = R_lower * sonic_velocity
        vortex_strength_max = R_upper * np.sqrt(2 * gas.Cp * T_tr1) * (1 - 1e-12)
        if vortex_strength_min >= vortex_strength_max:
            raise ValueError("The rotor surface radii admit no fully supersonic vortex flow.")

        # Calculate the relative inlet total density used throughout the vortex section.
        rho_tr1 = gas.calculate_density(p_tr1, T_tr1)

        # Calculate one passage's massflow for a trial vortex_strength. Writing density as a temperature ratio avoids
        # division by the small static temperature near the vortex_strength_max.

        # Define a function that calculates local mass flux for the given radius and vortex strength. This function
        # will be integrated over R for some assumed vortex_strength and multiplies by the blade span to return a
        # massflow per passage. This massflow will be then iteratively compared with actual massflow in order to find
        # correct vortex_strength.
        def calculate_mass_flux(radius, vortex_strength):
            velocity = vortex_strength / radius
            temperature_ratio = 1 - velocity ** 2 / (2 * gas.Cp * T_tr1)
            density = rho_tr1 * temperature_ratio ** (gas.Cp / gas.R - 1)
            return density * velocity

        # Define a function that calculates massflow per passage using the vortex model.
        def calculate_vortex_massflow(vortex_strength):
            # Integrate across the vortex section and multiply by the rotor blade span.
            massflow_per_span, _ = quad(lambda radius: calculate_mass_flux(radius, vortex_strength), R_upper, R_lower,
                                        epsabs=0., epsrel=1e-8)
            return turbine.l_rotor * massflow_per_span

        # On this branch every local Mach is at least one, so integrated massflow decreases as vortex_strength increases.
        # Reject a massflow outside this interval.
        massflow_max = calculate_vortex_massflow(vortex_strength_min)
        massflow_min = calculate_vortex_massflow(vortex_strength_max)
        if not massflow_min <= mdot_passage <= massflow_max:
            raise ValueError("No fully supersonic vortex flow carries the effective rotor passage massflow.")

        # Match the effective passage massflow, then obtain each surface Mach number from the velocity at the stored
        # radius of the surface.
        vortex_strength = toms748(lambda vortex_strength: calculate_vortex_massflow(vortex_strength) - mdot_passage,
                                  vortex_strength_min, vortex_strength_max, xtol=1e-6*vortex_strength_min, rtol=1e-6)
        # Obtain velocities and temperatures at the rotor blade surfaces
        surface_velocities = vortex_strength / np.array([R_upper, R_lower])
        surface_temperatures = T_tr1 - surface_velocities**2 / (2 * gas.Cp)
        # Obtain Mach numbers there and return them
        M_rotor_upper_surface, M_rotor_lower_surface = surface_velocities / np.sqrt(
            gas.gamma * gas.R * surface_temperatures)
        return M_rotor_upper_surface, M_rotor_lower_surface

    def sweep_over_Tt0_PR_RPM(self, turbine: Turbine1D, gas: IdealGas, loss_model: TraupelLossModel,
                              t_t0_array, PR_array, RPM_array, p_downstream, starting_limit_check, anchor_Tt0_PR_RPM=None,
                              LE_correction_for_starting=None, no_threads=None, entropy_fraction_at_rotor_throat=0,
                              turbine_type=None, initial_solution_at_anchor_point=None):
        """A method to sweep over given ranges of inlet total temperature, PR and RPM to obtain off-design point
         analysis results at each combination of these variables. PR is always total-to-static: downstream static
          pressure is fixed and inlet total pressure is PR*p_downstream.

        :param Turbine1D turbine: Turbine object with fixed geometry and angle attributes. Design results may be
         omitted with an explicit turbine_type, anchor_Tt0_PR_RPM and initial_solution_at_anchor_point.
        :param IdealGas gas: IdealGas object with a model of the working gas.
        :param TraupelLossModel loss_model: Loss model used by analyse_turbine.
        :param array_like t_t0_array: Increasing inlet total temperatures, K. A scalar selects one temperature.
        :param array_like PR_array: Increasing total-to-static pressure ratios, all greater than one.
        :param array_like RPM_array: Increasing positive rotor speeds, 1/min.
        :param float p_downstream: Fixed downstream static pressure, Pa.
        :param bool starting_limit_check: Boolean whether starting diagnostics are calculated after convergence.
        :param array_like or None anchor_Tt0_PR_RPM: (T_t0, total-to-static PR, RPM) operating point, solved first.
         Ignored when the stored on-design conditions and solution estimates are available; that design point is
          always used to find anchor point in the grid and need not lie on the requested grid. Otherwise
           anchor_Tt0_PR_RPM is required, together with initial_solution_at_anchor_point, and must lie on the grid.
            Default None.
        :param bool or None LE_correction_for_starting: LE correction choice, or None to use the stored choice in
         Turbine1D.
        :param int or None no_threads: Maximum number of threads. None uses the available logical CPUs. Each worker
         uses private copies of turbine, gas and loss_model; the supplied objects are not modified.
        :param float entropy_fraction_at_rotor_throat: Fraction of aerodynamic rotor entropy at its throat, [0, 1].
        :param str or None turbine_type: "subsonic" or "supersonic_impulse" when design M_s1 is unavailable.
         Available design M_s1 takes precedence and turbine_type is ignored in that case.
         The same type is used for initial-guess repair and every operating-point analysis.
        :param array_like or None initial_solution_at_anchor_point: Initial guess of p_1 and three entropy rises
         at the anchor_Tt0_PR_RPM. Ignored when the on-design point is available. In this case stored on-design point
         entropy estimates and p_1 are always used, scaling p_1 by the anchor point to design point inlet total pressure ratio
          (since p_downstream for anchor point may differ from that on-design point). Otherwise required together with
           anchor_Tt0_PR_RPM. Default None.
        :return: Stored sweep results: [T_t0_grid, RPM_grid, PR_grid, results_grid]. Each grid has shape
         (number of temperatures, number of speeds, number of pressure ratios). Each results_grid cell contains
          (analysis_results, blade_row_results, loss_model_results), including None values for failed
           points.
        :rtype: list[numpy.ndarray]
        :raises ValueError: If input arrays, downstream pressure, thread count, turbine type, throat configuration,
         throat entropy fraction, anchor or initial solution are invalid or required seed data are missing.
        :raises RuntimeError: If the required anchor operating point does not converge.
        """

        # The process of sweeping over the operating points is as follows. For the first t_t0, the process starts at PR
        # and RPM closest to design point if it is available (this point is called anchor point). The solution at
        # on-desing operating point is then used as initial solution for this anchor point, with p_1 being scalled
        # proportionally by the total inlet pressure. In such case, anchor_Tt0_PR_RPM and
        # initial_solution_at_anchor_point inputs are ignored. If design results are unavailable, both inputs are
        # required. turbine_type is also required if design M_s1 is unavailable.
        # After solving for this first anchor point, two threads start then sweeping along PR for
        # that RPM curve and solving these operating points - one thread increases PR and another decreases PR. Two
        # more threads start working up and down RPM values for that initial PR value. Once, these anchor points on new
        # RPM curves are solved, two new threads start working up and down PR values like for initial RPM curve. For
        # the initial grid point, the on design point analysis results (if available) or initial_solution_at_anchor_point
        # provide an initial solution Then, for the next operating points, solution for the closest PR values at the
        # same RPM is used as initial solution. If there isno such converged solution,
        # solution for closest PR value at the closest RPM is used instead as initial solution.
        # To help convergence, if the solution for the next operating point fails, the PR or RPM step is
        # halved up to 8 times. The next operating point is then reached with smaller steps, through intermediate
        # solutions, which can be used as initial values for the next points. These intermediate points are not stored
        # in the sweep results. After sweep results are obtained for the first t_t0, algorithm repeats the whole
        # procedure for another t_t0, and so on. The only difference is that before PR/RPM step is halved, solution
        # from the same RPM and PR at previous t_t0 is attempted as initial solution.

        # To solve previously unconverged points, another sweep is performed. For given t_t0, this sweep
        # iterates over the boundary of unconverged region and uses closest converged solution at the same t_t0
        # as initial solution. After resolving this boundary, the sweep uses it as initial solution for another
        # set of unconverged points and so on, until all unconverged points were swept over again.
        # Multithreading is again used. After this sweep is performed for the first t_t0, it is again performed
        # for another t_t0, and so on.

        # Converged neighbours supply a pressure-normalized prediction of all four solution variables for the solution
        # of the next operating point. Interpolate across gaps of RPM curve when both sides are solved, otherwise use
        # limited secant extrapolation. Each initial guess for the next operating point is repaired
        # before analyse_turbine so energy and continuity allow feasible velocity triangle. Recovery sweep also
        # uses this same procedure for the prediction and repair of the initial guess for the next operating point.

        # Sweep logic diagram:
        #  TurbineMap.sweep_over_Tt0_PR_RPM
        #    |
        #    +--> Validate t_t0_array, PR_array, RPM_array, p_downstream, throat fraction and no_threads
        #    |      Invalid sweep settings --> raise ValueError
        #    +--> Create T_t0, RPM, PR and operating-point result grids
        #    |      p_t0 = PR*p_downstream; p_2 = p_downstream throughout the sweep
        #    |      Design point available --> use its coordinates and estimates; ignore both anchor inputs
        #    |      Otherwise --> require on-grid anchor_Tt0_PR_RPM and initial_solution_at_anchor_point
        #    |      Start the requested grid at the sampled RPM and PR nearest to the anchor
        #    +--> Solve the exact anchor using design estimates when available, or the required supplied guess
        #    |      Failure --> raise RuntimeError; convergence --> retain anchor as an initial-guess source
        #    +--> Create ThreadPoolExecutor; get_worker_models supplies private model copies once per thread
        #    |      get_worker_models --> (turbine, gas, loss_model) for that executing thread
        #    |
        #    +--> FOR EACH t_t0: complete main sweep and recovery before the next temperature --------+
        #    |      Create shared cache of converged (RPM, PR) results                               |
        #    |      |                                                                                |
        #    |      +--> solve_requested_grid_point(anchor_RPM_index, anchor_PR_index)                |
        #    |      |      Solve the nearest grid point, or reuse the exact anchor if it matches      |
        #    |      |                                                                                |
        #    |      +--> submit_sweep_job: schedule four continuation directions in the thread pool   |
        #    |      |      +--> sweep_PR_from_anchor(..., -1): decrease PR at anchor RPM               |
        #    |      |      +--> sweep_PR_from_anchor(..., +1): increase PR at anchor RPM               |
        #    |      |      +--> sweep_RPM_from_anchor(-1): decrease RPM at anchor PR                   |
        #    |      |      +--> sweep_RPM_from_anchor(+1): increase RPM at anchor PR                   |
        #    |      |             Each new RPM anchor --> submit PR-decreasing and PR-increasing jobs |
        #    |      |      Each job calls solve_requested_grid_point for its requested grid points    |
        #    |      |      These jobs store results; their return value is None                       |
        #    |      |                                                                                |
        #    |      +--> OPERATING-POINT PROCEDURE (shared by main sweep and recovery)                 |
        #    |      |      solve_requested_grid_point(RPM_index, PR_index)                            |
        #    |      |        |                                                                       |
        #    |      |        v                                                                       |
        #    |      |      solve_target_operating_point((RPM, PR))                                    |
        #    |      |        +--> Already in converged cache? Yes --> reuse the result tuple          |
        #    |      |        +--> Otherwise select nearby converged sources                           |
        #    |      |        |      Prefer the same RPM curve; also use nearby RPM/PR lines           |
        #    |      |        |      calculate_grid_step_distance --> normalized squared distance      |
        #    |      |        |      Previous-temperature result or exact anchor can supply a guess    |
        #    |      |        +--> try_operating_point(target, source, source_results, ...)             |
        #    |      |        |      +--> __predict_initial_solution --> estimated solution vector      |
        #    |      |        |      |      Interpolate when points bracket the target                 |
        #    |      |        |      |      Otherwise use limited extrapolation or one source          |
        #    |      |        |      +--> get_worker_models --> private model objects                  |
        #    |      |        |      +--> __repair_initial_solution --> repaired solution vector       |
        #    |      |        |      |      Adjust the guess for energy and continuity compatibility   |
        #    |      |        |      +--> analyse_turbine --> three result dictionaries                 |
        #    |      |        |      |      Escaped numerical error --> create_failed_operating_point_results
        #    |      |        |      |      That helper returns the same three-dictionary tuple        |
        #    |      |        |      +--> Cache successful solutions; return the result tuple          |
        #    |      |        |                                                                       |
        #    |      |        +--> Failed target? Try other source predictions and previous-temperature guess
        #    |      |        +--> Still numerically unresolved? continue_along_sweep_coordinate       |
        #    |      |        |      Halve PR/RPM steps up to eight times for this target               |
        #    |      |        |      Converged intermediate --> retry destination from that solution   |
        #    |      |        |      Both coordinates differ? Align PR first, then move along RPM      |
        #    |      |        |      Return destination result tuple; physical branch failure stops retries
        #    |      |        +--> Return converged or failed operating-point result tuple             |
        #    |      |        |                                                                       |
        #    |      |        v                                                                       |
        #    |      |      Store the requested grid cell under the shared lock                        |
        #    |      |      Never replace a converged result with a failed result                      |
        #    |      |      Intermediate points remain in the cache, outside the requested output grid |
        #    |      |      Update main-sweep progress; report_recovered_grid_point updates recovery   |
        #    |      |      Return (analysis_results, blade_row_results, loss_model_results)          |
        #    |      |                                                                                |
        #    |      +--> Wait until all main-sweep jobs, including newly submitted PR jobs, finish     |
        #    |      |                                                                                |
        #    |      +--> RECOVERY LOOP ---------------------------------------------------------+     |
        #    |      |      Record initially unresolved grid points for recovery progress        |     |
        #    |      |      Copy cached successes at requested coordinates into the output grid  |     |
        #    |      |      Select unresolved points adjacent to converged grid points           |     |
        #    |      |      No such points? --> finish recovery                                  |     |
        #    |      |      Parallel solve_requested_grid_point calls use the SAME point procedure|     |
        #    |      |        Prediction includes interpolation across gaps on the RPM curve     |     |
        #    |      |      New grid points recovered? Yes --> advance unresolved boundary ------+     |
        #    |      |                                 No  --> finish recovery                         |
        #    |      |      report_recovered_grid_point counts each recovered point once; returns None|
        #    |      |      Print recovered percentage relative to the initially unresolved set        |
        #    |      |                                                                                |
        #    |      +--> Keep converged results as sources for the next temperature ------------------+
        #    |
        #    +--> Store self.sweep_results = [T_t0_grid, RPM_grid, PR_grid, results_grid]
        #    |      Grid shape: (number of temperatures, number of RPMs, number of PRs)
        #    |      Each results_grid cell: (analysis_results, blade_row_results, loss_model_results)
        #    |      Failed cells retain None calculated values and the operating-point failure flags
        #    +--> Print final percentage of requested grid points that converged
        #    +--> Return self.sweep_results; plotting is a separate plot_turbine_map call

        # Create a meshgrid of t_t0, PR and RPM combinations
        inlet_total_temperatures, PR_values, RPM_values = [np.atleast_1d(np.asarray(sample_values, dtype=float))
            for sample_values in (t_t0_array, PR_array, RPM_array)]

        # Check the sample axes before creating numerical jobs. Keep their increasing order in the stored grids.
        for sample_values, sample_array_name in (
            (inlet_total_temperatures, "t_t0_array"), (PR_values, "PR_array"), (RPM_values, "RPM_array")):
            # Reject empty, nonfinite, nonpositive or unordered sample coordinates.
            if (sample_values.ndim != 1 or not sample_values.size or not np.all(np.isfinite(sample_values))
                or np.any(sample_values <= 0) or np.any(np.diff(sample_values) <= 0)):
                raise ValueError(f"{sample_array_name} must contain increasing, finite, positive values.")

        # Retrieve the stored design conditions and solution estimates before selecting the anchor.
        design_analysis_results = turbine.analysis_results_at_design_point
        design_conditions = [design_analysis_results[key] for key in ("T_t0", "p_t0", "p_2", "RPM")]
        solution_keys = ("p_1", "delta_s_stator", "delta_s_rotor", "delta_s_rotor_additional")
        design_initial_estimates = [design_analysis_results[key] for key in solution_keys]
        # The design point is available only when all required conditions and solution estimates are not None.
        design_point_available = all(design_value is not None
                                     for design_value in design_conditions + design_initial_estimates)
        # Always select the available on-design point to find an anchor point, ignoring the supplied anchor and initial solution.
        if design_point_available:
            anchor_operating_point = np.array([design_conditions[0], design_conditions[1] / design_conditions[2],
                                               design_conditions[3]], dtype=float)
        # Without a complete design point, require the user to supply both the anchor and its initial solution.
        else:
            # Require anchor coordinates when the stored design results cannot provide the anchor and its guess.
            if anchor_Tt0_PR_RPM is None:
                raise ValueError("anchor_Tt0_PR_RPM must be provided when the on-design operating point is unavailable.")
            # Require the corresponding initial solution instead of using incomplete design estimates.
            if initial_solution_at_anchor_point is None:
                raise ValueError("initial_solution_at_anchor_point must be provided when the on-design operating point"
                                 " is unavailable.")
            anchor_operating_point = np.array(anchor_Tt0_PR_RPM, dtype=float, copy=True)
        # Check that the selected anchor describes finite, positive conditions and a pressure ratio above one.
        if (anchor_operating_point.shape != (3,) or not np.all(np.isfinite(anchor_operating_point))
                or np.any(anchor_operating_point <= 0) or anchor_operating_point[1] <= 1):
            raise ValueError("anchor_Tt0_PR_RPM must contain a finite, positive T_t0, PR greater than one and"
                             " finite, positive RPM.")
        anchor_grid_indices = []
        # Locate a required user-supplied anchor exactly; an available design point can find an anchor on the grid that
        # omits it.
        for coordinate, sample_values, sample_array_name in zip(
                anchor_operating_point, (inlet_total_temperatures, PR_values, RPM_values),
                ("t_t0_array", "PR_array", "RPM_array")):
            matching_indices = np.flatnonzero(sample_values == coordinate)
            # Require grid membership only for a user-supplied anchor when no complete design point is available.
            if not matching_indices.size and not design_point_available:
                raise ValueError(f"anchor_Tt0_PR_RPM must be on the requested grid: {coordinate} is absent from"
                                 f" {sample_array_name}.")
            # Use the nearest sampled coordinate when the selected on-design anchor lies between or outside samples.
            anchor_grid_indices.append(int(matching_indices[0]) if matching_indices.size
                                       else int(np.argmin(abs(sample_values - coordinate))))
        anchor_Tt0, anchor_PR, anchor_RPM = map(float, anchor_operating_point)
        anchor_PR_index, anchor_RPM_index = anchor_grid_indices[1:]

        # Require expansion, positive downstream pressure and a rotor throat entropy fraction between zero and one.
        if (np.any(PR_values <= 1) or not np.isfinite(p_downstream) or p_downstream <= 0
            or not np.isfinite(entropy_fraction_at_rotor_throat) or not 0 <= entropy_fraction_at_rotor_throat <= 1):
            raise ValueError("PR must exceed one, downstream pressure must be positive,"
                             " and throat fraction must be in [0, 1].")

        # Accept only a positive integer when the user explicitly selects the worker count.
        if no_threads is not None and (not isinstance(no_threads, (int, np.integer)) or no_threads < 1):
            raise ValueError("no_threads must be a positive integer or None.")

        # Prepare the sweep
        worker_count = ((getattr(os, "process_cpu_count", os.cpu_count)() or 1) if no_threads is None else int(no_threads))
        inlet_total_temperature_grid, RPM_grid, PR_grid = np.meshgrid(
            inlet_total_temperatures, RPM_values, PR_values, indexing="ij")
        operating_point_results_grid = np.empty(inlet_total_temperature_grid.shape, dtype=object)
        operating_point_results_grid.fill(None)
        anchor_p_t0 = anchor_PR * p_downstream
        initial_operating_point = (anchor_RPM, anchor_PR)
        # Always use the available design estimates for the anchor derived from on-design analysis results,
        # ignoring the supplied initial guess.
        if design_point_available:
            initial_estimates = np.array(design_initial_estimates, dtype=float)
            design_p_t0 = design_analysis_results["p_t0"]
            # Preserve the design p_1/p_t0 ratio if the sweep uses a different downstream pressure.
            initial_estimates[0] *= anchor_p_t0 / design_p_t0
        # Copy the required user-supplied guess when the stored design point is unavailable.
        else:
            initial_estimates = np.array(initial_solution_at_anchor_point, dtype=float, copy=True)
        # Validate all four estimates before attempting the anchor solve.
        if (initial_estimates.shape != (4,) or not np.all(np.isfinite(initial_estimates))
                or np.any(initial_estimates[1:] < 0)
                or initial_estimates[0] < 1e-12 * anchor_p_t0
                or initial_estimates[0] > anchor_p_t0):
            raise ValueError("initial_solution_at_anchor_point must contain a bounded, finite p_1 and three finite,"
                             " nonnegative entropy rises.")
        RPM_grid_step = np.min(np.diff(RPM_values)) if RPM_values.size > 1 else max(RPM_values[0], 1.0)
        PR_grid_step = np.min(np.diff(PR_values)) if PR_values.size > 1 else max(PR_values[0], 1.0)
        thread_local_model_storage = local()
        sweep_state_lock = Lock()
        previous_temperature_results = {}

        # Count requested grid points across all inlet temperatures and report each five-percent milestone once.
        number_of_grid_points = operating_point_results_grid.size
        number_of_calculated_grid_points = 0
        next_progress_percentage = 5
        print("Sweep in progress. 0.00% of grid points calculated.", flush=True)

        # Define a function that will give each numerical worker private model objects once, then reuse them for its
        # later operating points.
        def get_worker_models():
            # Create private copies once per thread so simultaneous operating points cannot overwrite model state.
            if not hasattr(thread_local_model_storage, "models"):
                thread_local_model_storage.models = deepcopy((turbine, gas, loss_model))
            return thread_local_model_storage.models

        # Establish the anchor before any other grid point is solved.
        anchor_turbine, anchor_gas, anchor_loss_model = get_worker_models()
        initial_results = self.analyse_turbine(
            turbine=anchor_turbine, gas=anchor_gas, loss_model=anchor_loss_model,
            initial_solution=initial_estimates, p_t0=anchor_p_t0, t_t0=anchor_Tt0,
            p_downstream=p_downstream, RPM=anchor_RPM, starting_limit_check=starting_limit_check,
            LE_correction_for_starting=LE_correction_for_starting,
            entropy_fraction_at_rotor_throat=entropy_fraction_at_rotor_throat, turbine_type=turbine_type)
        # Stop the sweep if its anchor did not converge, since no converged starting solution is available.
        if not initial_results[0].get("converged"):
            raise RuntimeError(f"Anchor operating point did not converge: {initial_results[0]['failure_reason']}")

        # Define a function that will measure distance in grid steps so pressure ratio and RPM have comparable weights
        # for cross-curve guesses.
        def calculate_grid_step_distance(first_operating_point, second_operating_point):
            return (((first_operating_point[0] - second_operating_point[0]) / RPM_grid_step) ** 2
                    + ((first_operating_point[1] - second_operating_point[1]) / PR_grid_step) ** 2)

        # Iterate over operating points.
        with ThreadPoolExecutor(max_workers=worker_count) as sweep_executor:
            # Complete the main sweep and recovery at this inlet temperature before advancing to the next temperature.
            for temperature_index, t_t0 in enumerate(inlet_total_temperatures):
                # Keep converged points and continuation intermediates at this temperature available to all workers. A
                # failed point never replaces a converged one in this pool or in operating_point_results_grid. Cache
                # keys are (RPM, PR); each result tuple contains analysis, blade-row and loss dictionaries.
                converged_results_by_operating_point = (
                    {initial_operating_point: initial_results} if t_t0 == anchor_Tt0 else {})
                pending_sweep_jobs = set()

                # Recovery tracking stays empty during the main sweep and is initialized from its unresolved points.
                unrecovered_grid_point_indices = set()
                number_of_initially_unconverged_grid_points = 0
                next_recovery_progress_percentage = 5

                # Define a function that will report each recovered grid point once. Callers hold sweep_state_lock while
                # updating stored results.
                def report_recovered_grid_point(grid_point_indices):
                    nonlocal next_recovery_progress_percentage
                    # Ignore points outside the initial unresolved set, including points already counted as recovered.
                    if grid_point_indices not in unrecovered_grid_point_indices:
                        return
                    RPM_index, PR_index = grid_point_indices
                    # Count recovery only after the requested grid location contains a converged result.
                    if not operating_point_results_grid[temperature_index, RPM_index, PR_index][0].get("converged"):
                        return
                    unrecovered_grid_point_indices.remove(grid_point_indices)
                    number_of_recovered_grid_points = (number_of_initially_unconverged_grid_points
                                                      - len(unrecovered_grid_point_indices))
                    # Keep the initial unresolved-point count fixed and print crossed milestones in ascending order.
                    while (next_recovery_progress_percentage <= 100 and number_of_recovered_grid_points * 100
                           >= next_recovery_progress_percentage * number_of_initially_unconverged_grid_points):
                        print("Recovery sweep of unconverged points in progress. "
                              f"{next_recovery_progress_percentage:.2f} % of all unconverged points recovered.",
                              flush=True)
                        next_recovery_progress_percentage += 5

                # Define a function that will retain imposed conditions and failure flags when a numerical error occurs
                # before analyse_turbine reaches its own failure handler, for example when an initial estimate is
                # outside its bounds.
                def create_failed_operating_point_results(target_operating_point):
                    failed_analysis_results = dict.fromkeys(design_analysis_results)
                    failed_analysis_results.update(T_t0=float(t_t0),
                        RPM=float(target_operating_point[0]), p_t0=float(target_operating_point[1] * p_downstream),
                        p_2=float(p_downstream), converged=False, failure_reason="unconverged solution")
                    return (failed_analysis_results, dict.fromkeys(turbine.blade_row_results_at_design_point),
                        dict.fromkeys(turbine.loss_model_results_at_design_point))

                # Define a function that will try interpolation first, then one-sided predictions from nearby sources,
                # including both sides of a gap. Before halving, also try the same PR/RPM point from the previous
                # temperature if available.
                def solve_target_operating_point(target_operating_point):
                    # Take a consistent snapshot of converged results while holding the shared sweep-state lock.
                    with sweep_state_lock:
                        cached_operating_point_results = converged_results_by_operating_point.get(target_operating_point)
                        available_converged_results = list(converged_results_by_operating_point.items())
                    # Return an already converged target instead of solving it again.
                    if cached_operating_point_results is not None:
                        return cached_operating_point_results
                    initial_guess_sources = []
                    # Choose initial-guess sources from the converged operating points currently available at this
                    # temperature.
                    if available_converged_results:
                        converged_results_at_target_RPM = [(operating_point, operating_point_results)
                            for operating_point, operating_point_results in available_converged_results
                            if operating_point[0] == target_operating_point[0]]
                        nearest_results_on_RPM_curve = (
                            min(converged_results_at_target_RPM, key=lambda converged_point_and_results: abs(
                                    converged_point_and_results[0][1] - target_operating_point[1]))
                            if converged_results_at_target_RPM
                            else min(available_converged_results, key=lambda converged_point_and_results: (
                                    abs(converged_point_and_results[0][0] - target_operating_point[0]),
                                    abs(converged_point_and_results[0][1] - target_operating_point[1]))))
                        nearest_results_in_grid_steps = min(available_converged_results,
                            key=lambda converged_point_and_results: calculate_grid_step_distance(
                                converged_point_and_results[0], target_operating_point))
                        initial_guess_sources.extend((nearest_results_on_RPM_curve, nearest_results_in_grid_steps))
                        # Keep a source on either side available if interpolation or extrapolation from the first
                        # source fails. This matters when a gap separates distinct nonlinear solution basins.
                        # Coordinate index 1 varies PR at fixed RPM; index 0 varies RPM at fixed PR.
                        for sweep_coordinate_index in (1, 0):
                            # Keep a source on each side of the target, checking decreasing and increasing coordinate
                            # directions.
                            for sweep_direction in (-1, 1):
                                converged_results_on_same_sweep_line = [(operating_point, operating_point_results)
                                    for operating_point, operating_point_results in available_converged_results
                                    if operating_point[1 - sweep_coordinate_index]
                                    == target_operating_point[1 - sweep_coordinate_index]
                                    and (operating_point[sweep_coordinate_index]
                                        - target_operating_point[sweep_coordinate_index]) * sweep_direction > 0]
                                # Add the closest converged point on this side of the same constant-RPM or constant-PR
                                # line.
                                if converged_results_on_same_sweep_line:
                                    initial_guess_sources.append(min(converged_results_on_same_sweep_line,
                                            key=lambda converged_point_and_results: abs(
                                                converged_point_and_results[0][sweep_coordinate_index]
                                                - target_operating_point[sweep_coordinate_index])))
                    previous_temperature_point_results = previous_temperature_results.get(target_operating_point)
                    # Also retain a converged result at the same RPM and PR from the previous inlet temperature.
                    if previous_temperature_point_results is not None and previous_temperature_point_results[0].get("converged"):
                        initial_guess_sources.append((target_operating_point, previous_temperature_point_results))
                    # Use the converged anchor when no other converged source is available.
                    if not initial_guess_sources:
                        initial_guess_sources.append((initial_operating_point, initial_results))
                    results_by_initial_guess = {}
                    number_of_step_halvings = 0

                    # Define a function that will reuse identical attempts within this target solve. Store successful
                    # intermediate points only in converged_results_by_operating_point, not in the requested result
                    # grid.
                    def try_operating_point(operating_point, source_operating_point, source_results, interpolate=False):
                        # Read the trial-point cache and predictor sources together under the shared sweep-state lock.
                        with sweep_state_lock:
                            cached_trial_point_results = converged_results_by_operating_point.get(operating_point)
                            converged_results_for_prediction = list(converged_results_by_operating_point.items())
                        # Reuse a converged trial point even when it was found by another worker.
                        if cached_trial_point_results is not None:
                            return cached_trial_point_results
                        # Previous-temperature results are standalone guesses; do not combine their entropy values with
                        # current-temperature neighbours in a secant or interpolation formula.
                        if source_results[0]["T_t0"] != t_t0:
                            converged_results_for_prediction = []
                        initial_solution_estimate = self.__predict_initial_solution(source_operating_point, source_results,
                            operating_point, converged_results_for_prediction, p_downstream, interpolate)
                        # Identify an attempt by its (RPM, PR) point and its four pressure/entropy estimates.
                        predicted_guess_cache_key = (operating_point, tuple(initial_solution_estimate))
                        # Reuse an attempt with the same operating point and predicted solution vector.
                        if predicted_guess_cache_key in results_by_initial_guess:
                            return results_by_initial_guess[predicted_guess_cache_key]
                        worker_turbine, worker_gas, worker_loss_model = get_worker_models()
                        initial_solution_estimate = self.__repair_initial_solution(
                            initial_solution_estimate, worker_turbine, worker_gas, worker_loss_model,
                            operating_point[1] * p_downstream, float(t_t0), p_downstream, operating_point[0],
                            turbine_type=turbine_type)
                        repaired_guess_cache_key = (operating_point, tuple(initial_solution_estimate))
                        # Reuse an attempt when repair produces a solution vector that has already been tried at this
                        # point.
                        if repaired_guess_cache_key in results_by_initial_guess:
                            results_by_initial_guess[predicted_guess_cache_key] = results_by_initial_guess[
                                repaired_guess_cache_key]
                            return results_by_initial_guess[predicted_guess_cache_key]
                        # Analyse the trial operating point with the worker model objects and repaired initial
                        # solution.
                        try:
                            operating_point_results = self.analyse_turbine(
                                worker_turbine, worker_gas, worker_loss_model, initial_solution_estimate,
                                operating_point[1] * p_downstream, float(t_t0), p_downstream, operating_point[0],
                                starting_limit_check, LE_correction_for_starting, entropy_fraction_at_rotor_throat,
                                turbine_type=turbine_type)
                        # Retain a failed result if numerical or arithmetic errors escape the operating-point analysis.
                        except (ValueError, RuntimeError, ArithmeticError):
                            operating_point_results = create_failed_operating_point_results(operating_point)
                        results_by_initial_guess[predicted_guess_cache_key] = results_by_initial_guess[
                            repaired_guess_cache_key] = operating_point_results
                        # Make a converged trial point available to later predictions and continuation steps.
                        if operating_point_results[0].get("converged"):
                            # Publish the result while holding the lock used by all sweep workers.
                            with sweep_state_lock:
                                converged_results_by_operating_point[operating_point] = operating_point_results
                        return operating_point_results

                    # Define a function that will halve a PR or RPM interval from a converged anchor. Retry the original
                    # destination after every successful midpoint; share the eight-halving budget across both coordinate
                    # directions.
                    def continue_along_sweep_coordinate(anchor_operating_point, source_results,
                                                        destination_operating_point):
                        nonlocal number_of_step_halvings
                        destination_results = try_operating_point(
                            destination_operating_point, anchor_operating_point, source_results)
                        # Stop continuation when the destination converges or branch validation gives a physical
                        # failure.
                        if (destination_results[0].get("converged")
                            or destination_results[0].get("failure_reason") != "unconverged solution"):
                            return destination_results
                        sweep_coordinate_index = (1 if anchor_operating_point[0] == destination_operating_point[0] else 0)
                        halving_interval_endpoint = destination_operating_point
                        # Share at most eight step halvings across all continuation attempts for this target.
                        while number_of_step_halvings < 8:
                            midpoint_coordinate_value = (anchor_operating_point[sweep_coordinate_index]
                                + halving_interval_endpoint[sweep_coordinate_index]) / 2
                            # Stop if floating-point rounding leaves no distinct midpoint between the interval
                            # endpoints.
                            if (midpoint_coordinate_value == anchor_operating_point[sweep_coordinate_index]
                                or midpoint_coordinate_value == halving_interval_endpoint[sweep_coordinate_index]):
                                break
                            midpoint_operating_point = list(anchor_operating_point)
                            midpoint_operating_point[sweep_coordinate_index] = midpoint_coordinate_value
                            midpoint_operating_point = tuple(midpoint_operating_point)
                            number_of_step_halvings += 1
                            operating_point_results = try_operating_point(
                                midpoint_operating_point, anchor_operating_point, source_results, interpolate=True)
                            # Use a converged midpoint as the new anchor before retrying the original destination.
                            if operating_point_results[0].get("converged"):
                                anchor_operating_point, source_results = (midpoint_operating_point, operating_point_results)
                                destination_results = try_operating_point(
                                    destination_operating_point, anchor_operating_point, source_results)
                                # Return a converged destination or a physical branch failure without taking further
                                # midpoint steps.
                                if (destination_results[0].get("converged")
                                    or destination_results[0].get("failure_reason") != "unconverged solution"):
                                    return destination_results
                                halving_interval_endpoint = destination_operating_point
                            # Stop halving this interval when the midpoint fails physical branch validation.
                            elif operating_point_results[0].get("failure_reason") != "unconverged solution":
                                break
                            # If the midpoint fails numerically, shorten the interval toward the last converged anchor.
                            else:
                                halving_interval_endpoint = midpoint_operating_point
                        return destination_results

                    # Interpolate across a bracketed gap first, then try predictions from each available side. Both
                    # main-sweep and recovery calls enter here before introducing intermediate points.
                    operating_point_results = try_operating_point(target_operating_point,
                        initial_guess_sources[0][0], initial_guess_sources[0][1], interpolate=True)
                    # Accept the interpolated prediction when it converges, or retain its physical branch failure.
                    if (operating_point_results[0].get("converged")
                        or operating_point_results[0].get("failure_reason") != "unconverged solution"):
                        return operating_point_results
                    # Try a one-sided prediction from each available source before introducing continuation midpoints.
                    for source_operating_point, source_results in initial_guess_sources:
                        operating_point_results = try_operating_point(
                            target_operating_point, source_operating_point, source_results)
                        # Stop trying other guesses after convergence or a physical branch-validation failure.
                        if (operating_point_results[0].get("converged")
                            or operating_point_results[0].get("failure_reason") != "unconverged solution"):
                            return operating_point_results
                    # Refresh available converged sources after other workers may have published new results.
                    with sweep_state_lock:
                        available_converged_results = list(converged_results_by_operating_point.items())
                    # Return the numerical failure if no converged anchor is available for continuation.
                    if not available_converged_results:
                        return operating_point_results
                    anchor_operating_point, source_results = min(available_converged_results,
                        key=lambda converged_point_and_results: calculate_grid_step_distance(
                            converged_point_and_results[0], target_operating_point))
                    # Align PR first if the closest usable anchor differs in both RPM and PR, then move along RPM.
                    if (anchor_operating_point[0] != target_operating_point[0]
                        and anchor_operating_point[1] != target_operating_point[1]):
                        PR_aligned_operating_point = (anchor_operating_point[0], target_operating_point[1])
                        PR_aligned_point_results = continue_along_sweep_coordinate(
                            anchor_operating_point, source_results, PR_aligned_operating_point)
                        # Do not continue along RPM when the preceding PR alignment failed.
                        if not PR_aligned_point_results[0].get("converged"):
                            return operating_point_results
                        anchor_operating_point, source_results = PR_aligned_operating_point, PR_aligned_point_results
                    return continue_along_sweep_coordinate(anchor_operating_point, source_results, target_operating_point)

                # Define a function that will store only requested points, preserving a previously converged result if
                # another worker found it.
                def solve_requested_grid_point(RPM_index, PR_index):
                    # Share progress counters across all temperatures and numerical workers.
                    nonlocal number_of_calculated_grid_points, next_progress_percentage
                    target_operating_point = (float(RPM_values[RPM_index]), float(PR_values[PR_index]))
                    operating_point_results = solve_target_operating_point(target_operating_point)
                    # Protect the shared result grid while checking and updating the requested location.
                    with sweep_state_lock:
                        stored_operating_point_results = operating_point_results_grid[temperature_index, RPM_index, PR_index]
                        # Write the new result only if this grid point is still empty or unresolved.
                        if stored_operating_point_results is None or not stored_operating_point_results[0].get("converged"):
                            operating_point_results_grid[temperature_index, RPM_index, PR_index] = (operating_point_results)
                        # Count only the first completed attempt at this requested point, excluding recovery retries.
                        if stored_operating_point_results is None:
                            number_of_calculated_grid_points += 1
                            # Print crossed milestones under the lock so parallel workers cannot repeat or reorder them.
                            while (next_progress_percentage <= 100 and number_of_calculated_grid_points * 100
                                   >= next_progress_percentage * number_of_grid_points):
                                print(f"Sweep in progress. {next_progress_percentage:.2f}% of grid points calculated.",
                                      flush=True)
                                next_progress_percentage += 5
                        # Recovery retries use the same storage path and can now advance the recovery counter.
                        report_recovered_grid_point((RPM_index, PR_index))
                    return operating_point_results

                # Define a function that will sweep away from the sampled PR nearest to the anchor point. After a failure,
                # solve_target_operating_point selects its next guess from the closest available converged points,
                # including other RPM curves and continuation intermediates.
                def sweep_PR_from_anchor(RPM_index, sweep_direction):
                    sweep_stop_index = PR_values.size if sweep_direction > 0 else -1
                    # Visit each remaining PR index on this side of the anchor.
                    for PR_index in range(anchor_PR_index + sweep_direction, sweep_stop_index, sweep_direction):
                        solve_requested_grid_point(RPM_index, PR_index)

                # Define a function that will publish dynamically added work before its parent job finishes so one
                # worker also remains safe.
                def submit_sweep_job(job_function, *job_arguments):
                    sweep_job = sweep_executor.submit(job_function, *job_arguments)
                    # Protect the shared set of pending jobs while adding the newly submitted future.
                    with sweep_state_lock:
                        pending_sweep_jobs.add(sweep_job)

                # Define a function that will move to new RPM curves at the sampled PR nearest to the anchor point and
                # launch both PR directions as each grid anchor is found.
                def sweep_RPM_from_anchor(sweep_direction):
                    sweep_stop_index = RPM_values.size if sweep_direction > 0 else -1
                    # Visit the remaining RPM indices on this side of the anchor RPM.
                    for RPM_index in range(anchor_RPM_index + sweep_direction, sweep_stop_index, sweep_direction):
                        solve_requested_grid_point(RPM_index, anchor_PR_index)
                        submit_sweep_job(sweep_PR_from_anchor, RPM_index, -1)
                        submit_sweep_job(sweep_PR_from_anchor, RPM_index, 1)

                solve_requested_grid_point(anchor_RPM_index, anchor_PR_index)
                submit_sweep_job(sweep_PR_from_anchor, anchor_RPM_index, -1)
                submit_sweep_job(sweep_PR_from_anchor, anchor_RPM_index, 1)
                submit_sweep_job(sweep_RPM_from_anchor, -1)
                submit_sweep_job(sweep_RPM_from_anchor, 1)
                # Wait until every main-sweep job, including jobs submitted by other jobs, has finished.
                while True:
                    # Copy the pending-job set under the lock before waiting outside the protected section.
                    with sweep_state_lock:
                        sweep_jobs_to_wait_for = set(pending_sweep_jobs)
                    # Leave the waiting loop only when no main-sweep jobs remain registered.
                    if not sweep_jobs_to_wait_for:
                        break
                    completed_sweep_jobs, _unfinished_sweep_jobs = wait(sweep_jobs_to_wait_for, return_when=FIRST_COMPLETED)
                    # Retrieve each completed job result so worker exceptions are reported to the calling thread.
                    for sweep_job in completed_sweep_jobs:
                        sweep_job.result()
                    # Remove completed futures while retaining any jobs submitted during the wait.
                    with sweep_state_lock:
                        pending_sweep_jobs.difference_update(completed_sweep_jobs)

                # Assemble sweep results
                temperature_results_grid = operating_point_results_grid[temperature_index]

                # Fix the recovery denominator to the points still unconverged after the main sweep at this temperature.
                unrecovered_grid_point_indices = {tuple(grid_point_indices)
                    for grid_point_indices in np.ndindex(temperature_results_grid.shape)
                    if not temperature_results_grid[grid_point_indices][0].get("converged", False)}
                number_of_initially_unconverged_grid_points = len(unrecovered_grid_point_indices)
                # Do not announce a recovery sweep when every requested point has already converged.
                if number_of_initially_unconverged_grid_points:
                    print("Recovery sweep of unconverged points in progress. "
                          "0.00 % of all unconverged points recovered.", flush=True)

                # Do recovery sweep
                while True:
                    # A continuation solve can land exactly on another requested point. Publish those cached successes
                    # before checking the boundary; off-grid intermediate points remain unstored.
                    with sweep_state_lock:
                        # Check every requested RPM/PR grid location for a converged continuation result in the shared
                        # cache.
                        for grid_RPM_index, grid_PR_index in np.ndindex(temperature_results_grid.shape):
                            cached_operating_point_results = converged_results_by_operating_point.get(
                                (float(RPM_values[grid_RPM_index]), float(PR_values[grid_PR_index])))
                            # Store a cached success at this requested location; off-grid continuation points remain
                            # unstored.
                            if cached_operating_point_results is not None:
                                temperature_results_grid[grid_RPM_index, grid_PR_index] = (cached_operating_point_results)
                                # Include requested points recovered through cached continuation solutions.
                                report_recovered_grid_point((grid_RPM_index, grid_PR_index))
                    converged_operating_point_mask = np.array(
                        [[grid_point_results[0].get("converged", False) for grid_point_results in RPM_curve_results]
                            for RPM_curve_results in temperature_results_grid], dtype=bool)
                    unresolved_boundary_grid_indices = []
                    # Inspect every unresolved grid location for an immediately adjacent converged operating point.
                    for RPM_index, PR_index in np.argwhere(~converged_operating_point_mask):
                        adjacent_grid_indices = ((RPM_index - 1, PR_index),
                            (RPM_index + 1, PR_index), (RPM_index, PR_index - 1), (RPM_index, PR_index + 1))
                        # Queue the unresolved point if an in-bounds grid neighbour has converged; adjacency is along
                        # PR or RPM.
                        if any(0 <= grid_RPM_index < RPM_values.size and 0 <= grid_PR_index < PR_values.size
                            and converged_operating_point_mask[grid_RPM_index, grid_PR_index]
                            for grid_RPM_index, grid_PR_index in adjacent_grid_indices):
                            unresolved_boundary_grid_indices.append((int(RPM_index), int(PR_index)))
                    # Stop recovery when no unresolved grid point touches a converged one.
                    if not unresolved_boundary_grid_indices:
                        break
                    boundary_retry_results = list(
                        sweep_executor.map(lambda grid_point_indices: solve_requested_grid_point(*grid_point_indices),
                            unresolved_boundary_grid_indices))
                    # Stop after a complete boundary retry adds no converged requested operating points.
                    if not any(operating_point_results[0].get("converged")
                        for operating_point_results in boundary_retry_results):
                        break
                # Report the actual recovered fraction after recovery converges or stops making progress.
                if number_of_initially_unconverged_grid_points:
                    recovered_grid_point_percentage = 100 * (number_of_initially_unconverged_grid_points
                        - len(unrecovered_grid_point_indices)) / number_of_initially_unconverged_grid_points
                    print("Recovery sweep of unconverged points done. "
                          f"{recovered_grid_point_percentage:.2f} % of all unconverged points recovered.", flush=True)
                previous_temperature_results = {
                    (float(RPM_values[grid_RPM_index]), float(PR_values[grid_PR_index])): temperature_results_grid[
                        grid_RPM_index, grid_PR_index]
                    for grid_RPM_index, grid_PR_index in np.ndindex(temperature_results_grid.shape)}

        self.sweep_results = [inlet_total_temperature_grid, RPM_grid, PR_grid, operating_point_results_grid]
        # Report convergence after all main-sweep and recovery jobs have finished.
        number_of_converged_grid_points = sum(grid_point_results[0].get("converged", False)
            for grid_point_results in operating_point_results_grid.flat)
        converged_grid_point_percentage = 100 * number_of_converged_grid_points / number_of_grid_points
        print(f"Sweep done. {converged_grid_point_percentage:.2f}% of grid points converged", flush=True)
        return self.sweep_results

    def __predict_initial_solution(self, source_operating_point, source_results, target_operating_point,
                                   available_converged_results, p_downstream, interpolate=True):
        """Predict p_1 and three entropy rises from previously converged operating points.
         Pressure is predicted as p_1/p_t0. If interpolate=True and converged points exist at both lower and higher
          PR on the target RPM curve, interpolate between them. Otherwise, try interpolation between lower and
           higher RPM at the target PR.

         If interpolation is not used, two nearby converged points on the same RPM curve or constant-PR line to
          provide secant extrapolation. Extrapolation is used only when the target is no farther from
           the chosen source than twice the PR or RPM spacing between those two converged points. If no suitable pair
            can be used, reuse the chosen source point's three entropy estimates and p_1/p_t0. This also covers having
             only one usable converged operating point.

        :param tuple source_operating_point: (RPM, PR) coordinates of the chosen converged point used as a starting guess.
        :param tuple source_results: Analysis, blade-row and loss result dictionaries for source_operating_point.
        :param tuple target_operating_point: Requested (RPM, PR) coordinates.
        :param list available_converged_results: Pairs of (RPM, PR) coordinates and converged results at the same inlet
         temperature.
        :param float p_downstream: Fixed downstream static pressure, Pa.
        :param bool interpolate: Boolean whether to prefer interpolation across a bracketed gap.
        :return: Initial p_1 and three entropy estimates in physical units.
        :rtype: numpy.ndarray
        """

        # Normalize only pressure so estimates remain comparable when inlet total pressure changes with PR.
        def get_pressure_normalized_solution(operating_point_results):
            operating_point_analysis_results = operating_point_results[0]
            return np.array([operating_point_analysis_results["p_1"] / operating_point_analysis_results["p_t0"],
                    operating_point_analysis_results["delta_s_stator"],
                    operating_point_analysis_results["delta_s_rotor"],
                    operating_point_analysis_results["delta_s_rotor_additional"]], dtype=float)

        # Solution components are p_1/p_t0, delta_s_stator, delta_s_rotor and delta_s_rotor_additional. Operating-point
        # coordinates use index 0 for RPM and index 1 for total-to-static PR.
        predicted_solution = get_pressure_normalized_solution(source_results)

        # A gap on the target RPM curve has two known sides. Interpolate between its closest lower and upper PR; use
        # the same rule along RPM if only the constant-PR line brackets the target.
        if interpolate:
            # Look for PR brackets at the target RPM first, then RPM brackets at the target PR.
            for sweep_coordinate_index in (1, 0):
                converged_results_on_same_sweep_line = [(operating_point, operating_point_results)
                    for operating_point, operating_point_results in available_converged_results
                    if operating_point[1 - sweep_coordinate_index]
                    == target_operating_point[1 - sweep_coordinate_index]]
                lower_coordinate_results = [(operating_point, operating_point_results)
                    for operating_point, operating_point_results in converged_results_on_same_sweep_line
                    if operating_point[sweep_coordinate_index] < target_operating_point[sweep_coordinate_index]]
                higher_coordinate_results = [(operating_point, operating_point_results)
                    for operating_point, operating_point_results in converged_results_on_same_sweep_line
                    if operating_point[sweep_coordinate_index] > target_operating_point[sweep_coordinate_index]]
                # Interpolate only when this coordinate has converged sources below and above the target.
                if lower_coordinate_results and higher_coordinate_results:
                    lower_bracketing_point, lower_bracketing_results = max(lower_coordinate_results,
                        key=lambda converged_point_and_results: converged_point_and_results[0][sweep_coordinate_index])
                    upper_bracketing_point, upper_bracketing_results = min(higher_coordinate_results,
                        key=lambda converged_point_and_results: converged_point_and_results[0][sweep_coordinate_index])
                    prediction_interval_fraction = (
                        target_operating_point[sweep_coordinate_index] - lower_bracketing_point[sweep_coordinate_index]) / (
                        upper_bracketing_point[sweep_coordinate_index] - lower_bracketing_point[sweep_coordinate_index])
                    predicted_solution = get_pressure_normalized_solution(
                        lower_bracketing_results) + prediction_interval_fraction * (
                        get_pressure_normalized_solution(upper_bracketing_results)
                        - get_pressure_normalized_solution(lower_bracketing_results))
                    predicted_solution[0] *= target_operating_point[1] * p_downstream
                    return predicted_solution

        # If no bracket is used, extrapolate the trend behind the chosen source. Limit extrapolation to twice that
        # interval; a distant target instead starts from the pressure-scaled source and may need step halving.
        for sweep_coordinate_index in (1, 0):
            # Skip a coordinate unless source and target share the other coordinate and differ along this one.
            if (source_operating_point[1 - sweep_coordinate_index]
                != target_operating_point[1 - sweep_coordinate_index]
                or source_operating_point[sweep_coordinate_index] == target_operating_point[sweep_coordinate_index]):
                continue
            converged_results_on_same_sweep_line = [(operating_point, operating_point_results)
                for operating_point, operating_point_results in available_converged_results
                if operating_point[1 - sweep_coordinate_index] == source_operating_point[1 - sweep_coordinate_index]
                and operating_point[sweep_coordinate_index] != source_operating_point[sweep_coordinate_index]]
            target_coordinate_direction = np.sign(
                target_operating_point[sweep_coordinate_index] - source_operating_point[sweep_coordinate_index])
            results_behind_source_point = [(operating_point, operating_point_results)
                for operating_point, operating_point_results in converged_results_on_same_sweep_line
                if (operating_point[sweep_coordinate_index] - source_operating_point[sweep_coordinate_index])
                * target_coordinate_direction < 0]
            # Use another converged point on this same sweep line to estimate the local solution trend.
            if converged_results_on_same_sweep_line:
                previous_operating_point, previous_point_results = min(
                    results_behind_source_point or converged_results_on_same_sweep_line,
                    key=lambda converged_point_and_results: abs(converged_point_and_results[0][sweep_coordinate_index]
                        - source_operating_point[sweep_coordinate_index]))
                prediction_interval_fraction = (
                    (target_operating_point[sweep_coordinate_index] - source_operating_point[sweep_coordinate_index]) /
                    (source_operating_point[sweep_coordinate_index] - previous_operating_point[sweep_coordinate_index]))
                # Limit extrapolation to twice the source interval so distant targets do not receive excessive
                # predictions.
                if abs(prediction_interval_fraction) <= 2:
                    predicted_solution += prediction_interval_fraction * (
                        predicted_solution - get_pressure_normalized_solution(previous_point_results))
            break

        # Keep the predictor within the numerical box bounds. Coupled temperature/velocity constraints are repaired
        # separately; these operations affect only the initial estimate, not the converged loss values.
        predicted_solution[0] = (np.clip(predicted_solution[0], 1e-12, 1 - 1e-12) * target_operating_point[1] * p_downstream)
        predicted_solution[1:] = np.maximum(predicted_solution[1:], 0.0)
        return predicted_solution

    def __repair_initial_solution(self, initial_solution, turbine: Turbine1D, gas: IdealGas,
                                  loss_model: TraupelLossModel, p_t0, t_t0, p_downstream, RPM, turbine_type=None):
        """Make an initial pressure/entropy estimate feasible for the turbine's initial solution branch.
         Energy and continuity bound stator temperature and mixed-out rotor temperature. When necessary, reduce
          guessed entropy rises inside those bounds or try nearby pressures, then check the complete trial state.
           Final entropy rises are still solved against the unchanged loss model.

        :param array_like initial_solution: Predicted p_1 and three entropy estimates; it is not modified.
        :param Turbine1D turbine: Turbine object with fixed geometry and on-design sizing results.
        :param IdealGas gas: Working-gas properties.
        :param TraupelLossModel loss_model: Loss model used to check the complete trial state.
        :param float p_t0: Target inlet total pressure, Pa.
        :param float t_t0: Target inlet total temperature, K.
        :param float p_downstream: Target downstream static pressure, Pa.
        :param float RPM: Target rotor speed, 1/min.
        :param str or None turbine_type: Fallback turbine type when design M_s1 is unavailable.
        :return: Feasible initial estimate, or the original estimate if repair is unsuccessful.
        :rtype: numpy.ndarray
        """

        # Check the same initial branch as analyse_turbine: the rotor starts unchoked for either turbine type.
        initial_solution_estimate = np.array(initial_solution, dtype=float, copy=True)
        design_M_s1 = turbine.analysis_results_at_design_point["M_s1"]
        # Give design_M_s1 precedence over turbine_type so repair uses the branch selected by analyse_turbine.
        initial_stator_choked = (float(design_M_s1) > 1 if design_M_s1 is not None
                                 else turbine_type == "supersonic_impulse")
        solution_branch = "CSUR" if initial_stator_choked else "USUR"
        # Calculate tangential blade speed u at the requested RPM and stored Euler radius.
        u = 2 * np.pi * RPM / 60 * turbine.R_Euler
        known_analysis_results = dict(T_t0=t_t0, p_t0=p_t0, p_2=p_downstream,
            RPM=RPM, omega=2 * np.pi * RPM / 60, u=u, C_rotor=0.0, entropy_fraction_at_rotor_throat=0.0)

        # Check whether a complete trial flow and loss calculation returns finite pressure and entropy updates.
        def is_initial_solution_feasible(solution_estimate):
            # Evaluate the existing flow model without accepting an invalid trial state as a usable initial guess.
            try:
                # Treat invalid floating-point operations as failed trial states during this feasibility check.
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    calculated_solution = self.__calculate_new_state(
                        solution_estimate, known_analysis_results.copy(), turbine, gas, loss_model, solution_branch)[0]
                return np.all(np.isfinite(calculated_solution))
            # Mark model or arithmetic failures as an infeasible initial guess so other repairs can be tried.
            except (ValueError, RuntimeError, ArithmeticError):
                return False

        # Keep an already feasible estimate unchanged; leave a nonfinite input to the normal solver failure handling.
        if not np.all(np.isfinite(initial_solution_estimate)) or is_initial_solution_feasible(initial_solution_estimate):
            return initial_solution_estimate

        # For a choked stator, its throat fixes massflow. For an unchoked stator, recalculate massflow from the guessed
        # station 1 state at the prescribed angle for each trial.
        admitted_annulus_area = turbine.admission_fraction * np.pi * (turbine.R_tip**2 - turbine.R_hub**2)
        critical_massflow_parameter = np.sqrt(gas.gamma / gas.R) * (2 / (gas.gamma + 1)) ** (
            (gas.gamma + 1) / (2 * (gas.gamma - 1)))
        mdot_ch_stator = (turbine.A_throat_stator * p_t0 / np.sqrt(t_t0) * critical_massflow_parameter
                          if initial_stator_choked else None)
        alpha_1 = turbine.alpha_1_metal

        # Try the predicted pressure first. Entropy reductions are initial-guess repairs; they do not cap losses.
        for pressure_estimate_multiplier in (1.0, 0.8, 1.2, 0.5, 2.0):
            inter_row_to_inlet_total_pressure_ratio = np.clip(
                initial_solution_estimate[0] / p_t0 * pressure_estimate_multiplier, 1e-12, 1 - 1e-12)
            p_1 = inter_row_to_inlet_total_pressure_ratio * p_t0
            T_1_ideal = t_t0 * inter_row_to_inlet_total_pressure_ratio ** (gas.R / gas.Cp)
            # The positive quadratic root enforces v_1_axial <= v_1. It is the limiting temperature when the entire
            # stator outlet velocity is axial; an unchoked stator only needs T_1 < T_t0 here.
            if initial_stator_choked:
                # Continuity gives v_1_axial = stator_axial_velocity_per_temperature*T_1.
                stator_axial_velocity_per_temperature = mdot_ch_stator * gas.R / (admitted_annulus_area * p_1)
                T_1_max = 2 * t_t0 / (1 + np.sqrt(1 + 2 * stator_axial_velocity_per_temperature**2 * t_t0 / gas.Cp))
            # For an unchoked stator, the initial temperature limit is the inlet total temperature.
            else:
                T_1_max = t_t0
            stator_entropy_limit = gas.Cp * np.log(T_1_max / T_1_ideal)
            # Skip a pressure estimate that leaves no positive stator entropy allowance.
            if stator_entropy_limit <= 0:
                continue
            # Try progressively smaller stator entropy guesses before moving to another pressure estimate.
            for stator_entropy_estimate_multiplier in (1.0, 0.8, 0.5, 0.2):
                delta_s_stator = min(max(initial_solution_estimate[1] * stator_entropy_estimate_multiplier, 0.0),
                    0.98 * stator_entropy_limit)
                T_1 = T_1_ideal * np.exp(delta_s_stator / gas.Cp)
                v_1_squared = 2 * gas.Cp * (t_t0 - T_1)
                trial_massflow = (mdot_ch_stator if initial_stator_choked
                    else admitted_annulus_area * p_1 / (gas.R * T_1) * np.sqrt(v_1_squared) * np.cos(alpha_1))
                v_1_axial = trial_massflow * gas.R * T_1 / (admitted_annulus_area * p_1)
                v_1_tangential = np.copysign(np.sqrt(max(0.0, v_1_squared - v_1_axial**2)), alpha_1)
                T_tr1 = T_1 + (v_1_axial**2 + (v_1_tangential - u) ** 2) / (2 * gas.Cp)

                # Bound total rotor entropy by v_ax <= w_2, using rothalpy and mixed-out continuity at p_2. Leave
                # an inward margin in the repaired guess so finite differences do not start on the boundary. Mixed-out
                # continuity gives v_ax = rotor_axial_velocity_per_temperature*T_2.
                rotor_axial_velocity_per_temperature = trial_massflow * gas.R / (admitted_annulus_area * p_downstream)
                T_2_max = 2 * T_tr1 / (1 + np.sqrt(1 + 2 * rotor_axial_velocity_per_temperature**2 * T_tr1 / gas.Cp))
                T_2_ideal = T_1 * (p_downstream / p_1) ** (gas.R / gas.Cp)
                rotor_total_entropy_limit = gas.Cp * np.log(T_2_max / T_2_ideal)
                # Skip a trial state that leaves no positive combined rotor entropy allowance.
                if rotor_total_entropy_limit <= 0:
                    continue
                delta_s_rotor = min(max(initial_solution_estimate[2], 0.0), 0.9 * rotor_total_entropy_limit)
                delta_s_rotor_additional = min(
                    max(initial_solution_estimate[3], 0.0), 0.98 * (rotor_total_entropy_limit - delta_s_rotor))
                repaired_initial_solution = np.array([p_1, delta_s_stator, delta_s_rotor, delta_s_rotor_additional])
                # Return the repaired estimate only after the complete flow and loss calculation is feasible.
                if is_initial_solution_feasible(repaired_initial_solution):
                    return repaired_initial_solution
        return initial_solution_estimate

    def plot_turbine_map(self, sweep_results=None, eta_type="eta_tt", plot_unstarted_regions=False,
                         plot_choked_rotor=False, plot_choked_stator=False, plot_unchoked_stator=False,
                         RPM_to_plot=None):
        """A method to plot corrected massflow, power and efficiency against total-to-static PR, with one figure for
         each stored inlet total temperature. Massflow curves are solid, shaft-power curves dashed and efficiency
          curves dotted. All three use the same RPM colour. Optional choking and starting subplots
           show each sampled PR/RPM point starting/choking state separately.

        :param list or None sweep_results: Grids returned by sweep_over_Tt0_PR_RPM, or None to use self.sweep_results.
        :param str eta_type: Efficiency result key: eta_tt, eta_ts, eta_poly_tt or eta_poly_ts.
        :param bool plot_unstarted_regions: Boolean whether the turbine starting region subplot is shown. Converged
         points with started_turbine=False are coloured; True or skipped checks are white.
        :param bool plot_choked_rotor: Boolean whether choked rotor regions are ploted.
        :param bool plot_choked_stator: Boolean whether choked stator regions are ploted. Usually selected for a
         subsonic turbine to highlight departure from its intended unchoked stator operation. Default False.
        :param bool plot_unchoked_stator: Boolean whether unchoked stator regions are coloured. Usually selected for a
         supersonic turbine to highlight departure from its intended choked stator operation.
        :param array_like or None RPM_to_plot: Optional subset of stored RPM curves to draw. Region panels always
         use the entire stored grid. None draws every RPM curve.
        :return: None. All figures are displayed with matplotlib.pyplot.show.
        :raises ValueError: If no sweep is available, grid shapes disagree or the efficiency/RPM selection is invalid.
        """

        # Retrieve the stored sweep when no explicit results were supplied, and select the efficiency axis title.
        sweep_results = self.sweep_results if sweep_results is None else sweep_results
        efficiency_labels = {"eta_tt": "Total-to-total isentropic efficiency [%]",
            "eta_ts": "Total-to-static isentropic efficiency [%]",
            "eta_poly_tt": "Total-to-total polytropic efficiency [%]",
            "eta_poly_ts": "Total-to-static polytropic efficiency [%]"}
        # Require a stored sweep and one of the supported efficiency result keys.
        if sweep_results is None or len(sweep_results) != 4 or eta_type not in efficiency_labels:
            raise ValueError("Provide sweep results and select eta_tt, eta_ts, eta_poly_tt or eta_poly_ts.")
        inlet_total_temperature_grid, RPM_grid, PR_grid, operating_point_results_grid = sweep_results
        # Check that performance results and all coordinate grids have the same three-dimensional shape.
        if np.ndim(operating_point_results_grid) != 3 or any(
            np.shape(sweep_coordinate_grid) != np.shape(operating_point_results_grid)
            for sweep_coordinate_grid in (inlet_total_temperature_grid, RPM_grid, PR_grid)):
            raise ValueError("All sweep grids must have the same three-dimensional shape.")
        RPM_values = np.asarray(RPM_grid[0, :, 0], dtype=float)
        selected_RPM_indices = np.arange(RPM_values.size)
        # Restrict performance curves to the requested RPM values when the user supplies a selection.
        if RPM_to_plot is not None:
            requested_RPM_values = np.atleast_1d(np.asarray(RPM_to_plot, dtype=float))
            # Reject an empty selection or RPM values that are absent from the stored sweep.
            if not requested_RPM_values.size or not np.all(np.isin(requested_RPM_values, RPM_values)):
                raise ValueError("RPM_to_plot must select stored RPM values.")
            selected_RPM_indices = np.flatnonzero(np.isin(RPM_values, requested_RPM_values))

        # Convert sampled PR and RPM values to cell edges for the region panels.
        def calculate_region_cell_edges(sample_coordinates):
            # Give a single sample a finite plotting width when no neighbouring sample defines its edges.
            if len(sample_coordinates) == 1:
                single_sample_half_width = max(abs(sample_coordinates[0]) * 0.025, 0.25)
                return np.array([sample_coordinates[0] - single_sample_half_width,
                        sample_coordinates[0] + single_sample_half_width])
            return np.r_[sample_coordinates[0] - (sample_coordinates[1] - sample_coordinates[0]) / 2,
                (sample_coordinates[:-1] + sample_coordinates[1:]) / 2,
                sample_coordinates[-1] + (sample_coordinates[-1] - sample_coordinates[-2]) / 2]

        # Select the requested classifications. Each is a separate transparent layer in its PR/RPM panel. Use vertical
        # and horizontal hatches for stator states. Opposite diagonals distinguish rotor choking from unstarted flow.
        # Each definition stores its enable flag, analysis result key, selected flag value, legend label, colour and
        # hatch pattern, in that order.
        region_plot_definitions = ((plot_choked_stator, "stator_choked", True, "Stator choked", "#639ac3", "|||"),
            (plot_unchoked_stator, "stator_choked", False, "Stator unchoked", "#60a374", "---"),
            (plot_choked_rotor, "rotor_choked", True, "Rotor choked", "#ed9c42", "\\" * 3),
            (plot_unstarted_regions, "started_turbine", False, "Turbine not started", "#d96948", "///"))
        region_panel_definitions = []
        # Include a choking panel when at least one stator or rotor choking classification is requested.
        if plot_choked_stator or plot_unchoked_stator or plot_choked_rotor:
            region_panel_definitions.append(
                ("Choking regions", region_plot_definitions[:3], "No selected choking state for plotting"))
        # Include the starting panel only when starting regions were requested.
        if plot_unstarted_regions:
            region_panel_definitions.append(("Turbine started regions", region_plot_definitions[3:], "Turbine started"))
        number_of_region_panels = len(region_panel_definitions)
        # Create a separate map and region panels for every stored inlet total temperature.
        for temperature_index in range(operating_point_results_grid.shape[0]):
            temperature_results_grid = operating_point_results_grid[temperature_index]
            inlet_total_temperature = float(inlet_total_temperature_grid[temperature_index, 0, 0])
            p_downstream = float(temperature_results_grid.flat[0][0]["p_2"])
            PR_values = np.asarray(PR_grid[temperature_index, 0], dtype=float)
            PR_cell_edges = calculate_region_cell_edges(PR_values)
            RPM_cell_edges = calculate_region_cell_edges(RPM_values)
            # Extract one performance array per quantity, with RPM along rows and PR along columns.
            performance_result_keys = ("mdot_corrected", "P_shaft", eta_type)
            corrected_massflow_grid, shaft_power_grid, efficiency_grid = [
                np.array([[grid_point_results[0].get(result_key) for grid_point_results in RPM_curve_results]
                        for RPM_curve_results in temperature_results_grid],
                    dtype=float) for result_key in performance_result_keys]
            converged_operating_point_mask = np.array(
                [[grid_point_results[0].get("converged", False) for grid_point_results in RPM_curve_results]
                    for RPM_curve_results in temperature_results_grid], dtype=bool)
            (corrected_massflow_grid[~converged_operating_point_mask],
                shaft_power_grid[~converged_operating_point_mask],
                efficiency_grid[~converged_operating_point_mask]) = (np.nan, np.nan, np.nan)

            # Keep the original three-axis curve style above the optional PR/RPM region panels.
            map_figure, subplot_axes = plt.subplots(
                1 + number_of_region_panels, 1, sharex=True, figsize=(12.4, 6.0 + 2.8 * number_of_region_panels),
                gridspec_kw={"height_ratios": [3.2] + [1.2] * number_of_region_panels, "hspace": 0.48})
            subplot_axes = np.atleast_1d(subplot_axes)
            corrected_massflow_axis = subplot_axes[0]
            shaft_power_axis = corrected_massflow_axis.twinx()
            efficiency_axis = corrected_massflow_axis.twinx()
            efficiency_axis.spines["right"].set_position(("outward", 65))
            map_figure.subplots_adjust(left=0.09, right=0.79, bottom=0.09 if number_of_region_panels else 0.15, top=0.92)
            # Draw corrected massflow, shaft power and efficiency for each selected RPM curve.
            for displayed_curve_index, RPM_index in enumerate(selected_RPM_indices):
                # Preserve NaN gaps instead of connecting curves across failed operating points.
                (corrected_massflow_curve,) = corrected_massflow_axis.plot(PR_values, corrected_massflow_grid[RPM_index], "-")
                (shaft_power_curve,) = shaft_power_axis.plot(
                    PR_values, shaft_power_grid[RPM_index] * 1e-3, "--", color=corrected_massflow_curve.get_color())
                efficiency_axis.plot(PR_values, efficiency_grid[RPM_index] * 100, ":",
                    color=corrected_massflow_curve.get_color(), linewidth=corrected_massflow_curve.get_linewidth())
                # Label RPM on the shaft-power curve, using integers and staggered positions as in the saved maps.
                converged_power_indices = np.flatnonzero(np.isfinite(shaft_power_grid[RPM_index]))
                # Place an RPM label only when the shaft-power curve contains at least one converged value.
                if converged_power_indices.size:
                    RPM_label_PR_index = converged_power_indices[int((displayed_curve_index + 0.5)
                            / len(selected_RPM_indices) * (converged_power_indices.size - 1))]
                    align_RPM_label_right = displayed_curve_index >= len(selected_RPM_indices) / 2
                    shaft_power_axis.annotate(f"{RPM_values[RPM_index]:.0f} RPM",
                        (PR_values[RPM_label_PR_index], shaft_power_grid[RPM_index, RPM_label_PR_index] * 1e-3),
                        xytext=(-3 if align_RPM_label_right else 3, 5),
                        ha="right" if align_RPM_label_right else "left",
                        textcoords="offset points", color=shaft_power_curve.get_color(), fontsize=8)
            corrected_massflow_axis.set(xlabel="" if number_of_region_panels else "Total-to-static pressure ratio [-]",
                xlim=(PR_cell_edges[0], PR_cell_edges[-1]), ylabel="Corrected massflow [kg/s]",
                title=f"Turbine PR - corrected massflow map for T_t0={inlet_total_temperature:g} K and p_2={p_downstream/1e5:g} bar")
            shaft_power_axis.set_ylabel("Turbine shaft power [kW]")
            efficiency_axis.set_ylabel(efficiency_labels[eta_type])
            corrected_massflow_axis.minorticks_on()
            corrected_massflow_axis.grid(True, which="major", alpha=0.6)
            corrected_massflow_axis.grid(True, which="minor", linestyle="--", alpha=0.25)
            corrected_massflow_axis.legend(handles=[Line2D([], [], color=".35", label="Corrected massflow"),
                    Line2D([], [], color=".35", linestyle="--", label="Shaft power"),
                    Line2D([], [], color=".35", linestyle=":", label="Efficiency")], fontsize=8, loc="upper left")
            # Explain an empty performance map when no operating point converged at this inlet temperature.
            if not np.any(converged_operating_point_mask):
                corrected_massflow_axis.text(
                    0.5, 0.5, "No converged operating points", transform=corrected_massflow_axis.transAxes, ha="center")

            # Draw every sampled operating point in its own PR/RPM cell. Light grey denotes failed meanline points in
            # both panels. In the starting panel, darker grey distinguishes failed starting checks;
            # started_turbine=True and skipped checks remain white.
            for region_panel_index, (region_axis,
                (region_panel_title, panel_region_plot_definitions,
                 white_region_legend_label)) in enumerate(zip(subplot_axes[1:], region_panel_definitions)):
                # Background values are 0 for meanline failure, 1 for converged white cells, and 2 for a failed
                # starting check. Coloured state layers are drawn over this background afterward.
                region_background_states = converged_operating_point_mask.astype(int)
                # Only the starting panel uses the diagnostic error message. A skipped check has no message and keeps
                # its white background; a failed check must also have a converged meanline solution.
                if panel_region_plot_definitions[0][1] == "started_turbine":
                    failed_starting_check_mask = np.array([[converged_operating_point_mask[grid_RPM_index, grid_PR_index]
                                and temperature_results_grid[grid_RPM_index, grid_PR_index][0].get("starting_analysis_message")
                                is not None for grid_PR_index in range(PR_values.size)]
                            for grid_RPM_index in range(RPM_values.size)], dtype=bool)
                    region_background_states[failed_starting_check_mask] = 2
                region_axis.pcolormesh(PR_cell_edges,
                    RPM_cell_edges, region_background_states, cmap=ListedColormap(["#e7e7e7", "white", "#a6a6a6"]),
                    vmin=-0.5, vmax=2.5, shading="flat", rasterized=True)
                region_legend_handles = [Patch(facecolor="#e7e7e7", edgecolor=".8", label="Meanline model did not converge"),
                    Patch(facecolor="white", edgecolor=".8", label=white_region_legend_label)]
                # Add a separate legend entry when starting diagnostics failed at any converged point.
                if np.any(region_background_states == 2):
                    region_legend_handles.append(
                        Patch(facecolor="#a6a6a6", edgecolor=".6", label="Turbine starting check did not succeed"))
                # Draw each enabled state as its own colour and hatch layer on the current region panel.
                for (plot_region_enabled, result_key, region_flag_value,
                    region_legend_label, region_colour, region_hatch) in panel_region_plot_definitions:
                    # Skip region definitions that the user did not request.
                    if not plot_region_enabled:
                        continue
                    # Mask failed points before drawing a state. A choked high-RPM cell must not colour a lower-RPM
                    # cell at the same PR. Failed starting checks retain their darker background.
                    region_operating_point_mask = np.array([[converged_operating_point_mask[grid_RPM_index, grid_PR_index]
                                and temperature_results_grid[grid_RPM_index, grid_PR_index][0].get(result_key)
                                is region_flag_value for grid_PR_index in range(PR_values.size)]
                            for grid_RPM_index in range(RPM_values.size)], dtype=bool)
                    region_cell_polygons = [[(PR_cell_edges[grid_PR_index], RPM_cell_edges[grid_RPM_index]),
                            (PR_cell_edges[grid_PR_index + 1], RPM_cell_edges[grid_RPM_index]),
                            (PR_cell_edges[grid_PR_index + 1], RPM_cell_edges[grid_RPM_index + 1]),
                            (PR_cell_edges[grid_PR_index], RPM_cell_edges[grid_RPM_index + 1])]
                        for grid_RPM_index, grid_PR_index in np.argwhere(region_operating_point_mask)]
                    # Keep each state's colour and hatch as a separate layer. Simultaneous stator and rotor
                    # classifications can overlap in a choking cell; starting is shown in its own panel.
                    if region_cell_polygons:
                        region_axis.add_collection(PolyCollection(region_cell_polygons, facecolor=region_colour,
                                edgecolor=region_colour, linewidth=0, alpha=0.22, hatch=region_hatch, rasterized=True))
                        region_legend_handles.append(Patch(facecolor=region_colour,
                                edgecolor=region_colour, alpha=0.22, hatch=region_hatch, label=region_legend_label))
                region_axis.set(xlabel=("Total-to-static pressure ratio [-]" if region_panel_index == number_of_region_panels - 1
                        else ""), xlim=(PR_cell_edges[0], PR_cell_edges[-1]),
                    ylim=(RPM_cell_edges[0], RPM_cell_edges[-1]), ylabel="RPM", title=region_panel_title)
                region_axis.grid(which="major", alpha=0.15)
                region_axis.ticklabel_format(axis="y", style="plain", useOffset=False)
                region_axis.legend(handles=region_legend_handles,
                    loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8, frameon=False)
        # Display every temperature figure together and keep the plotting method's return value as None.
        plt.show()
