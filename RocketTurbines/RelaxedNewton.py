import numpy as np

def solve_with_relaxed_newton(residual_function, initial_solution, solution_scales, solution_bounds,
                             xtol=1e-6, maxiter=300):
    """Find a vector root of a residual function with bounded Newton iterations with underrelaxation.
     Invalid trial states shorten a step instead of terminating the whole solve. Linear scaling improves
      conditioning. Every unscaled residual must be below xtol; at most maxiter Newton iterations are attempted.

    :param callable residual_function: Function returning a residual vector for the supplied solution estimate.
    :param numpy.ndarray initial_solution: Initial solution vector.
    :param numpy.ndarray solution_scales: Positive scales used to normalize solution variables and residuals.
    :param tuple solution_bounds: Lower and upper bounds on the solution variables.
    :param float xtol: Absolute tolerance on each unscaled residual component. Default 1e-6.
    :param int maxiter: Maximum number of Newton iterations. Default 300.
    :return: Converged solution vector.
    :rtype: numpy.ndarray
    :raises ValueError: If xtol or maxiter is invalid, or the current residual vector is nonfinite.
    :raises RuntimeError: If no feasible derivative or improving step exists, or iterations do not converge.
    """

    # Check the residual tolerance and allowed number of Newton iterations before starting the solve.
    if (not np.isfinite(xtol) or xtol <= 0
            or not isinstance(maxiter, (int, np.integer)) or maxiter < 1):
        raise ValueError("Relaxed Newton requires a finite, positive xtol and an integer maxiter >= 1.")

    # Work in scaled coordinates, but evaluate and accept residuals in their original units.
    solution = np.array(initial_solution, dtype=float, copy=True)/solution_scales
    # Express both solution bounds in the same scaled coordinates as the solution estimates.
    scaled_lower_solution_bounds, scaled_upper_solution_bounds = [
        np.asarray(bound)/solution_scales for bound in solution_bounds]

    # Calculate the scaled residual vector for a scaled solution estimate.
    def calculate_residual(scaled_solution_estimate):
        value = np.asarray(residual_function(scaled_solution_estimate*solution_scales))/solution_scales
        # Reject nonfinite residuals before using them to calculate a Jacobian or compare trial steps.
        if not np.all(np.isfinite(value)):
            raise ValueError("Relaxed Newton received nonfinite residuals.")
        return value

    # Construct each Jacobian column from feasible perturbations. Use a central difference when both sides
    # exist, a one-sided difference otherwise, and halve the perturbation if neither side can be evaluated.
    def calculate_jacobian(scaled_solution_estimate, residual):
        jacobian = np.empty((len(residual), len(scaled_solution_estimate)))
        # Build one Jacobian column per solution variable by perturbing that variable alone.
        for column in range(len(scaled_solution_estimate)):
            perturbation_size = 1e-6*max(1., abs(scaled_solution_estimate[column]))
            derivative = None
            # Try up to 22 perturbation sizes, halving perturbation_size when neither trial is feasible.
            for _ in range(22):
                # Create two trial solution vectors by increasing or decreasing only component column of
                # scaled_solution_estimate. All other components retain their current estimates.
                solution_with_positive_perturbation, solution_with_negative_perturbation = (
                    scaled_solution_estimate.copy(), scaled_solution_estimate.copy())
                solution_with_positive_perturbation[column] = min(
                    scaled_upper_solution_bounds[column], scaled_solution_estimate[column]+perturbation_size)
                solution_with_negative_perturbation[column] = max(
                    scaled_lower_solution_bounds[column], scaled_solution_estimate[column]-perturbation_size)
                residual_at_positive_perturbation = residual_at_negative_perturbation = None
                # Check whether the upper bound permits a positive perturbation of this solution variable.
                if solution_with_positive_perturbation[column] > scaled_solution_estimate[column]:
                    # Evaluate the perturbed state; staying within bounds alone does not ensure valid flow.
                    try:
                        residual_at_positive_perturbation = calculate_residual(solution_with_positive_perturbation)
                    # Discard an invalid positive perturbation. The negative one may still give a derivative.
                    except (ValueError, RuntimeError, ArithmeticError):
                        pass
                # Check whether the lower bound permits a negative perturbation of this solution variable.
                if solution_with_negative_perturbation[column] < scaled_solution_estimate[column]:
                    # Evaluate the negative perturbation independently of the positive perturbation.
                    try:
                        residual_at_negative_perturbation = calculate_residual(solution_with_negative_perturbation)
                    # Discard an invalid negative perturbation, leaving any valid positive result available.
                    except (ValueError, RuntimeError, ArithmeticError):
                        pass
                # Use a central difference when both perturbations of scaled_solution_estimate are feasible.
                if residual_at_positive_perturbation is not None and residual_at_negative_perturbation is not None:
                    derivative = (residual_at_positive_perturbation-residual_at_negative_perturbation) / (
                        solution_with_positive_perturbation[column]-solution_with_negative_perturbation[column])
                # Use a forward difference if only the positive perturbation could be evaluated.
                elif residual_at_positive_perturbation is not None:
                    derivative = (residual_at_positive_perturbation-residual) / (
                        solution_with_positive_perturbation[column]-scaled_solution_estimate[column])
                # Use a backward difference if only the negative perturbation could be evaluated.
                elif residual_at_negative_perturbation is not None:
                    derivative = (residual-residual_at_negative_perturbation) / (
                        scaled_solution_estimate[column]-solution_with_negative_perturbation[column])
                # Stop reducing the perturbation once a difference formula provides a derivative.
                if derivative is not None:
                    break
                # Neither perturbation was feasible, so try a smaller change in this solution variable.
                perturbation_size *= .5
            # Reject this Jacobian if no finite derivative was obtained for the current column.
            if derivative is None or not np.all(np.isfinite(derivative)):
                raise RuntimeError("No feasible finite difference for relaxed Newton.")
            jacobian[:, column] = derivative
        return jacobian

    # Recalculate a Newton iteration direction at every accepted point, up to the supplied iteration limit.
    for _ in range(maxiter):
        residual = calculate_residual(solution)
        # Accept the solution only when all unscaled residuals are below xtol.
        if np.all(np.abs(residual*solution_scales) < xtol):
            return solution*solution_scales
        jacobian = calculate_jacobian(solution, residual)
        # Solve jacobian*step = -residual in the least-squares sense, allowing a rank-deficient Jacobian.
        try:
            step = np.linalg.lstsq(jacobian, -residual, rcond=1e-12)[0]
        # Report a failed linear solve through the same RuntimeError handling as other numerical failures.
        except np.linalg.LinAlgError as error:
            raise RuntimeError("Relaxed Newton could not solve its linear system.") from error
        # Limit the largest scaled Newton step to 0.5 before searching for an acceptable relaxation.
        if np.max(np.abs(step)) > .5:
            step *= .5/np.max(np.abs(step))

        # Halve steps that violate bounds, produce an invalid flow state, or fail to reduce the residual norm.
        # If the Newton direction stalls, also try the negative gradient of the squared residual norm.
        accepted = False
        # Try the Newton direction first, then the negative gradient if no Newton trial is accepted.
        for direction in (step, -jacobian.T@residual):
            relaxation = 1.
            # Try up to 28 relaxation factors for this direction, halving after each rejected trial solution.
            for _ in range(28):
                scaled_trial_solution = solution+relaxation*direction
                # Evaluate scaled_trial_solution only if its components remain within the scaled solution bounds.
                if (np.all(scaled_trial_solution >= scaled_lower_solution_bounds)
                        and np.all(scaled_trial_solution <= scaled_upper_solution_bounds)):
                    # Check the full residual because a bounded trial solution can still produce invalid flow.
                    try:
                        scaled_trial_residual = calculate_residual(scaled_trial_solution)
                        # Accept a sufficient decrease in the scaled residual norm, or a trial solution that
                        # already meets every dimensional tolerance. Otherwise keep reducing relaxation.
                        if (np.linalg.norm(scaled_trial_residual) < (1-1e-4*relaxation)*np.linalg.norm(residual)
                            or np.all(np.abs(scaled_trial_residual*solution_scales) < xtol)):
                            solution = scaled_trial_solution
                            accepted = True
                            break
                    # An invalid trial state does not end the solve; retry with a shorter step.
                    except (ValueError, RuntimeError, ArithmeticError):
                        pass
                relaxation *= .5
            # Keep the accepted direction. Try the negative gradient only if the Newton direction failed.
            if accepted:
                break
        # End this solve if neither direction produced a feasible step with an acceptable residual decrease.
        if not accepted:
            raise RuntimeError("Relaxed Newton could not find a feasible improving step.")
    raise RuntimeError("Relaxed Newton iteration limit reached.")

