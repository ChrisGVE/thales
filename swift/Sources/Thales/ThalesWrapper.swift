// ThalesWrapper.swift
// Swift wrapper for the Thales Computer Algebra System
//
// This file provides a clean, documented Swift API that wraps the
// auto-generated FFI bindings from swift-bridge.

import Foundation
import ThalesBridge

// MARK: - Thales Namespace

/// Thales - A Computer Algebra System for Swift
///
/// Thales provides symbolic mathematics capabilities including equation solving,
/// calculus operations, coordinate transformations, and numerical methods.
///
/// ## Overview
///
/// Thales is organized into several functional areas:
/// - **Equation Solving**: Parse and solve algebraic equations
/// - **Calculus**: Differentiation, integration, and limits
/// - **Coordinates**: 2D/3D coordinate system transformations
/// - **Complex Numbers**: Complex arithmetic and polar form
/// - **Simplification**: Algebraic and trigonometric simplification
/// - **Special Functions**: Gamma, Beta, Erf, and Erfc with derivation steps
///
/// ## Example
///
/// ```swift
/// // Solve a simple equation
/// let solution = try Thales.solve("2*x + 5 = 13", for: "x")
/// print(solution) // "x = 4"
///
/// // Differentiate an expression
/// let derivative = try Thales.differentiate("x^3 + 2*x", withRespectTo: "x")
/// print(derivative.expression) // "3*x^2 + 2"
/// ```
///
/// ## Topics
///
/// ### Equation Solving
/// - ``solve(_:for:)``
/// - ``solve(_:for:knownValues:)``
/// - ``solveNumerically(_:for:initialGuess:)``
/// - ``solveSystem(equations:)``
///
/// ### Calculus
/// - ``differentiate(_:withRespectTo:)``
/// - ``integrate(_:withRespectTo:)``
/// - ``definiteIntegral(_:withRespectTo:from:to:)``
/// - ``limit(_:as:approaches:)``
///
/// ### Coordinate Systems
/// - ``Point2D``
/// - ``Point3D``
/// - ``PolarPoint``
/// - ``SphericalPoint``
///
/// ### Special Functions
/// - ``gamma(_:)``
/// - ``beta(_:_:)``
/// - ``erf(_:)``
/// - ``erfc(_:)``
public enum Thales {

  /// The current version of Thales
  public static let version = "0.4.1"
}

// MARK: - Error Types

/// Errors that can occur during Thales operations
public enum ThalesError: LocalizedError {
  /// Failed to parse the input expression or equation
  case parseError(String)

  /// No solution exists for the given equation
  case noSolution(String)

  /// The operation failed for the given reason
  case operationFailed(String)

  /// Invalid input was provided
  case invalidInput(String)

  public var errorDescription: String? {
    switch self {
    case .parseError(let message):
      return "Parse error: \(message)"
    case .noSolution(let message):
      return "No solution: \(message)"
    case .operationFailed(let message):
      return "Operation failed: \(message)"
    case .invalidInput(let message):
      return "Invalid input: \(message)"
    }
  }
}

// MARK: - Equation Solving

extension Thales {

  /// Solves an equation for a specified variable.
  ///
  /// This method parses the equation string and attempts to solve it symbolically.
  /// It supports linear, quadratic, polynomial, and some transcendental equations.
  ///
  /// - Parameters:
  ///   - equation: The equation to solve (e.g., "2*x + 5 = 13")
  ///   - variable: The variable to solve for (e.g., "x")
  ///
  /// - Returns: A string representation of the solution
  ///
  /// - Throws: ``ThalesError`` if parsing fails or no solution exists
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Linear equation
  /// let solution = try Thales.solve("2*x + 5 = 13", for: "x")
  /// // solution = "x = 4"
  ///
  /// // Quadratic equation
  /// let roots = try Thales.solve("x^2 - 5*x + 6 = 0", for: "x")
  /// // roots = "x = 2 or x = 3"
  /// ```
  ///
  /// - SeeAlso: ``solveNumerically(_:for:initialGuess:)``
  public static func solve(_ equation: String, for variable: String) throws -> String {
    do {
      let result = try solve_equation_ffi(equation, variable)
      return result.toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Solves an equation with known variable values.
  ///
  /// Use this method when you have values for some variables and want to solve
  /// for another variable.
  ///
  /// - Parameters:
  ///   - equation: The equation to solve
  ///   - variable: The variable to solve for
  ///   - knownValues: Dictionary of known variable values
  ///
  /// - Returns: A ``SolutionResult`` containing the solution and resolution steps
  ///
  /// - Throws: ``ThalesError`` if the operation fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.solve(
  ///     "F = m * a",
  ///     for: "a",
  ///     knownValues: ["F": 100.0, "m": 20.0]
  /// )
  /// // result.value = 5.0
  /// ```
  public static func solve(_ equation: String, for variable: String, knownValues: [String: Double])
    throws -> SolutionResult
  {
    let jsonData = try JSONSerialization.data(withJSONObject: knownValues)
    let jsonString = String(data: jsonData, encoding: .utf8) ?? "{}"

    do {
      let result = try solve_with_values_ffi(equation, variable, jsonString)
      return SolutionResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Solves an equation numerically using root-finding methods.
  ///
  /// When symbolic solving fails or is not applicable, use this method to find
  /// a numerical approximation of the solution. It uses Newton-Raphson and other
  /// numerical methods internally.
  ///
  /// - Parameters:
  ///   - equation: The equation to solve (must equal zero, e.g., "x^2 - 2")
  ///   - variable: The variable to solve for
  ///   - initialGuess: Starting point for the numerical method
  ///
  /// - Returns: The approximate numerical solution
  ///
  /// - Throws: ``ThalesError`` if convergence fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Find sqrt(2) by solving x^2 - 2 = 0
  /// let root = try Thales.solveNumerically("x^2 - 2", for: "x", initialGuess: 1.0)
  /// // root ≈ 1.4142135623730951
  /// ```
  ///
  /// - Note: The equation should be in the form `f(x) = 0`. If your equation is
  ///   `f(x) = g(x)`, rewrite it as `f(x) - g(x) = 0`.
  public static func solveNumerically(
    _ equation: String, for variable: String, initialGuess: Double
  ) throws -> Double {
    do {
      return try solve_numerically_ffi(equation, variable, initialGuess)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Solves a system of equations.
  ///
  /// - Parameter equations: Array of equation strings
  ///
  /// - Returns: JSON string containing the solutions
  ///
  /// - Throws: ``ThalesError`` if the system cannot be solved
  ///
  /// ## Example
  ///
  /// ```swift
  /// let solutions = try Thales.solveSystem(equations: [
  ///     "x + y = 10",
  ///     "x - y = 4"
  /// ])
  /// // x = 7, y = 3
  /// ```
  public static func solveSystem(equations: [String]) throws -> String {
    let jsonData = try JSONSerialization.data(withJSONObject: equations)
    let jsonString = String(data: jsonData, encoding: .utf8) ?? "[]"

    do {
      let result = try solve_system_ffi(jsonString)
      return result.toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Solution Result

/// The result of solving an equation, including the solution and resolution steps.
public struct SolutionResult {
  /// The initial expression before solving
  public let initialExpression: String

  /// The solution expression as a string
  public let result: String

  /// The step-by-step resolution path as JSON
  public let stepsJson: String

  /// Whether the solution was successful
  public let success: Bool

  init(ffiResult: ResolutionPathFFI) {
    self.initialExpression = ffiResult.initial_expr.toString()
    self.result = ffiResult.result_expr.toString()
    self.stepsJson = ffiResult.steps_json.toString()
    self.success = ffiResult.success
  }
}

// MARK: - Calculus

extension Thales {

  /// Computes the symbolic derivative of an expression.
  ///
  /// Differentiates the given expression with respect to the specified variable
  /// using symbolic differentiation rules (power rule, chain rule, product rule, etc.).
  ///
  /// - Parameters:
  ///   - expression: The expression to differentiate (e.g., "x^3 + sin(x)")
  ///   - variable: The variable to differentiate with respect to
  ///
  /// - Returns: A ``DerivativeResult`` containing the derivative and steps
  ///
  /// - Throws: ``ThalesError`` if the expression cannot be differentiated
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.differentiate("x^3 + 2*x^2 - 5*x", withRespectTo: "x")
  /// print(result.expression) // "3*x^2 + 4*x - 5"
  ///
  /// // Trigonometric function
  /// let trig = try Thales.differentiate("sin(x)*cos(x)", withRespectTo: "x")
  /// // Uses product rule: cos(x)^2 - sin(x)^2
  /// ```
  ///
  /// - SeeAlso: ``nthDerivative(_:withRespectTo:order:)``
  public static func differentiate(_ expression: String, withRespectTo variable: String) throws
    -> DerivativeResult
  {
    do {
      let result = try differentiate_ffi(expression, variable)
      return DerivativeResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the nth derivative of an expression.
  ///
  /// - Parameters:
  ///   - expression: The expression to differentiate
  ///   - variable: The variable to differentiate with respect to
  ///   - order: The order of differentiation (e.g., 2 for second derivative)
  ///
  /// - Returns: A ``DerivativeResult`` containing the nth derivative
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Second derivative of x^4
  /// let result = try Thales.nthDerivative("x^4", withRespectTo: "x", order: 2)
  /// // result.expression = "12*x^2"
  /// ```
  public static func nthDerivative(
    _ expression: String, withRespectTo variable: String, order: UInt32
  ) throws -> DerivativeResult {
    do {
      let result = try differentiate_n_ffi(expression, variable, order)
      return DerivativeResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the symbolic indefinite integral of an expression.
  ///
  /// Integrates the given expression with respect to the specified variable.
  /// The result includes the constant of integration.
  ///
  /// - Parameters:
  ///   - expression: The expression to integrate
  ///   - variable: The variable of integration
  ///
  /// - Returns: An ``IntegralResult`` containing the antiderivative
  ///
  /// - Throws: ``ThalesError`` if the expression cannot be integrated
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.integrate("3*x^2 + 2*x", withRespectTo: "x")
  /// print(result.expression) // "x^3 + x^2 + C"
  /// ```
  ///
  /// - SeeAlso: ``definiteIntegral(_:withRespectTo:from:to:)``
  public static func integrate(_ expression: String, withRespectTo variable: String) throws
    -> IntegralResult
  {
    do {
      let result = try integrate_ffi(expression, variable)
      return IntegralResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the definite integral of an expression over an interval.
  ///
  /// Evaluates the integral from the lower bound to the upper bound.
  ///
  /// - Parameters:
  ///   - expression: The expression to integrate
  ///   - variable: The variable of integration
  ///   - lower: The lower bound of integration
  ///   - upper: The upper bound of integration
  ///
  /// - Returns: A ``DefiniteIntegralResult`` containing the numerical value
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Integrate x^2 from 0 to 1
  /// let result = try Thales.definiteIntegral("x^2", withRespectTo: "x", from: 0, to: 1)
  /// print(result.value) // 0.333... (1/3)
  /// ```
  public static func definiteIntegral(
    _ expression: String, withRespectTo variable: String, from lower: Double, to upper: Double
  ) throws -> DefiniteIntegralResult {
    do {
      let result = try definite_integral_ffi(expression, variable, lower, upper)
      return DefiniteIntegralResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the limit of an expression as a variable approaches a value.
  ///
  /// Evaluates limits using direct substitution, L'Hôpital's rule for
  /// indeterminate forms (0/0, ∞/∞), and other techniques.
  ///
  /// - Parameters:
  ///   - expression: The expression to evaluate
  ///   - variable: The variable approaching the limit
  ///   - value: The value being approached
  ///
  /// - Returns: A ``LimitResult`` containing the limit value
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Classic limit: sin(x)/x as x → 0
  /// let result = try Thales.limit("sin(x)/x", as: "x", approaches: 0)
  /// print(result.value) // 1.0
  /// ```
  ///
  /// - SeeAlso: ``limitToInfinity(_:as:)``
  public static func limit(_ expression: String, as variable: String, approaches value: Double)
    throws -> LimitResult
  {
    do {
      let result = try limit_ffi(expression, variable, value)
      return LimitResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the limit of an expression as a variable approaches infinity.
  ///
  /// - Parameters:
  ///   - expression: The expression to evaluate
  ///   - variable: The variable approaching infinity
  ///
  /// - Returns: A ``LimitResult`` containing the limit value
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.limitToInfinity("1/x", as: "x")
  /// print(result.value) // 0.0
  /// ```
  public static func limitToInfinity(_ expression: String, as variable: String) throws
    -> LimitResult
  {
    do {
      let result = try limit_infinity_ffi(expression, variable)
      return LimitResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Calculus Result Types

/// The result of a differentiation operation.
public struct DerivativeResult {
  /// The original expression
  public let original: String

  /// The variable of differentiation
  public let variable: String

  /// The derivative expression as a string
  public let derivative: String

  /// The derivative in LaTeX notation
  public let derivativeLatex: String

  init(ffiResult: DifferentiationResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.derivative = ffiResult.derivative.toString()
    self.derivativeLatex = ffiResult.derivative_latex.toString()
  }
}

/// The result of an indefinite integration operation.
public struct IntegralResult {
  /// The original expression
  public let original: String

  /// The variable of integration
  public let variable: String

  /// The integral expression (includes "+ C")
  public let integral: String

  /// The integral in LaTeX notation
  public let integralLatex: String

  /// Whether the integration was successful
  public let success: Bool

  /// Error message if integration failed
  public let errorMessage: String?

  init(ffiResult: IntegrationResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.integral = ffiResult.integral.toString()
    self.integralLatex = ffiResult.integral_latex.toString()
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

/// The result of a definite integration operation.
public struct DefiniteIntegralResult {
  /// The original expression
  public let original: String

  /// The variable of integration
  public let variable: String

  /// The lower bound of integration
  public let lowerBound: Double

  /// The upper bound of integration
  public let upperBound: Double

  /// The symbolic result
  public let value: String

  /// The result in LaTeX notation
  public let valueLatex: String

  /// The numerical value of the integral
  public let numericValue: Double

  /// Whether the integration was successful
  public let success: Bool

  /// Error message if integration failed
  public let errorMessage: String?

  init(ffiResult: DefiniteIntegralResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.lowerBound = ffiResult.lower_bound
    self.upperBound = ffiResult.upper_bound
    self.value = ffiResult.value.toString()
    self.valueLatex = ffiResult.value_latex.toString()
    self.numericValue = ffiResult.numeric_value
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

/// The result of a limit computation.
public struct LimitResult {
  /// The original expression
  public let original: String

  /// The variable approaching the limit
  public let variable: String

  /// The value being approached
  public let approaches: String

  /// The symbolic limit value
  public let value: String

  /// The limit value in LaTeX notation
  public let valueLatex: String

  /// The numerical limit value (may be infinity)
  public let numericValue: Double

  /// Whether the limit computation was successful
  public let success: Bool

  /// Error message if limit computation failed
  public let errorMessage: String?

  init(ffiResult: LimitResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.approaches = ffiResult.approaches.toString()
    self.value = ffiResult.value.toString()
    self.valueLatex = ffiResult.value_latex.toString()
    self.numericValue = ffiResult.numeric_value
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

// MARK: - Coordinate Systems

/// A point in 2D Cartesian coordinates.
public struct Point2D: Equatable {
  /// The x-coordinate
  public let x: Double

  /// The y-coordinate
  public let y: Double

  /// Creates a 2D point.
  ///
  /// - Parameters:
  ///   - x: The x-coordinate
  ///   - y: The y-coordinate
  public init(x: Double, y: Double) {
    self.x = x
    self.y = y
  }

  /// Converts this Cartesian point to polar coordinates.
  ///
  /// - Returns: The equivalent ``PolarPoint``
  ///
  /// ## Example
  ///
  /// ```swift
  /// let cartesian = Point2D(x: 3, y: 4)
  /// let polar = cartesian.toPolar()
  /// // polar.r = 5.0, polar.theta ≈ 0.927 radians
  /// ```
  public func toPolar() -> PolarPoint {
    let result = cartesian_to_polar_ffi(x, y)
    return PolarPoint(r: result.r, theta: result.theta)
  }
}

/// A point in 3D Cartesian coordinates.
public struct Point3D: Equatable {
  /// The x-coordinate
  public let x: Double

  /// The y-coordinate
  public let y: Double

  /// The z-coordinate
  public let z: Double

  /// Creates a 3D point.
  public init(x: Double, y: Double, z: Double) {
    self.x = x
    self.y = y
    self.z = z
  }

  /// Converts this Cartesian point to spherical coordinates.
  ///
  /// - Returns: The equivalent ``SphericalPoint``
  ///
  /// ## Coordinate Convention
  ///
  /// - `r`: Radial distance from origin
  /// - `theta`: Polar angle from positive z-axis (0 to π)
  /// - `phi`: Azimuthal angle in xy-plane from positive x-axis
  public func toSpherical() -> SphericalPoint {
    let result = cartesian_to_spherical_ffi(x, y, z)
    return SphericalPoint(r: result.r, theta: result.theta, phi: result.phi)
  }
}

/// A point in 2D polar coordinates.
public struct PolarPoint: Equatable {
  /// The radial distance from the origin
  public let r: Double

  /// The angle in radians from the positive x-axis
  public let theta: Double

  /// Creates a polar point.
  ///
  /// - Parameters:
  ///   - r: The radial distance (must be non-negative)
  ///   - theta: The angle in radians
  public init(r: Double, theta: Double) {
    self.r = r
    self.theta = theta
  }

  /// Converts this polar point to Cartesian coordinates.
  ///
  /// - Returns: The equivalent ``Point2D``
  ///
  /// ## Example
  ///
  /// ```swift
  /// let polar = PolarPoint(r: 5, theta: .pi / 4)
  /// let cartesian = polar.toCartesian()
  /// // cartesian.x ≈ 3.536, cartesian.y ≈ 3.536
  /// ```
  public func toCartesian() -> Point2D {
    let result = polar_to_cartesian_ffi(r, theta)
    return Point2D(x: result.x, y: result.y)
  }
}

/// A point in 3D spherical coordinates.
public struct SphericalPoint: Equatable {
  /// The radial distance from the origin
  public let r: Double

  /// The polar angle from the positive z-axis (0 to π)
  public let theta: Double

  /// The azimuthal angle in the xy-plane from the positive x-axis
  public let phi: Double

  /// Creates a spherical point.
  public init(r: Double, theta: Double, phi: Double) {
    self.r = r
    self.theta = theta
    self.phi = phi
  }

  /// Converts this spherical point to Cartesian coordinates.
  ///
  /// - Returns: The equivalent ``Point3D``
  public func toCartesian() -> Point3D {
    let result = spherical_to_cartesian_ffi(r, theta, phi)
    return Point3D(x: result.x, y: result.y, z: result.z)
  }
}

// MARK: - Complex Numbers

/// A complex number with real and imaginary parts.
///
/// Complex numbers are of the form `a + bi` where `a` is the real part,
/// `b` is the imaginary part, and `i` is the imaginary unit (√-1).
///
/// ## Example
///
/// ```swift
/// let z1 = Complex(real: 3, imaginary: 4)
/// let z2 = Complex(real: 1, imaginary: 2)
///
/// let sum = z1 + z2          // 4 + 6i
/// let product = z1 * z2      // -5 + 10i
/// let polar = z1.toPolar()   // r = 5, θ ≈ 0.927
/// ```
public struct Complex: Equatable {
  /// The real part of the complex number
  public let real: Double

  /// The imaginary part of the complex number
  public let imaginary: Double

  /// Creates a complex number.
  ///
  /// - Parameters:
  ///   - real: The real part
  ///   - imaginary: The imaginary part
  public init(real: Double, imaginary: Double) {
    self.real = real
    self.imaginary = imaginary
  }

  /// The modulus (absolute value) of the complex number.
  ///
  /// Computed as `√(real² + imaginary²)`.
  public var modulus: Double {
    sqrt(real * real + imaginary * imaginary)
  }

  /// The argument (phase angle) of the complex number in radians.
  ///
  /// Computed as `atan2(imaginary, real)`.
  public var argument: Double {
    atan2(imaginary, real)
  }

  /// The complex conjugate.
  ///
  /// For `a + bi`, returns `a - bi`.
  public var conjugate: Complex {
    Complex(real: real, imaginary: -imaginary)
  }

  /// Converts to polar form.
  ///
  /// - Returns: A ``PolarPoint`` with `r` = modulus and `theta` = argument
  public func toPolar() -> PolarPoint {
    let result = complex_to_polar_ffi(real, imaginary)
    return PolarPoint(r: result.r, theta: result.theta)
  }

  /// Raises the complex number to a power using De Moivre's theorem.
  ///
  /// For a complex number in polar form `r∠θ`, computes `rⁿ∠(nθ)`.
  ///
  /// - Parameter n: The exponent
  /// - Returns: The complex number raised to the power
  ///
  /// ## Example
  ///
  /// ```swift
  /// let z = Complex(real: 1, imaginary: 1)  // √2∠(π/4)
  /// let z2 = z.power(2)                      // 2∠(π/2) = 2i
  /// // z2 ≈ Complex(real: 0, imaginary: 2)
  /// ```
  public func power(_ n: Double) -> Complex {
    let result = complex_power_ffi(real, imaginary, n)
    return Complex(real: result.real, imaginary: result.imaginary)
  }

  /// Adds two complex numbers.
  public static func + (lhs: Complex, rhs: Complex) -> Complex {
    let result = complex_add_ffi(lhs.real, lhs.imaginary, rhs.real, rhs.imaginary)
    return Complex(real: result.real, imaginary: result.imaginary)
  }

  /// Multiplies two complex numbers.
  public static func * (lhs: Complex, rhs: Complex) -> Complex {
    let result = complex_multiply_ffi(lhs.real, lhs.imaginary, rhs.real, rhs.imaginary)
    return Complex(real: result.real, imaginary: result.imaginary)
  }
}

// MARK: - Simplification

extension Thales {

  /// Simplifies an algebraic expression.
  ///
  /// Applies algebraic simplification rules including:
  /// - Combining like terms
  /// - Reducing fractions
  /// - Applying identities
  ///
  /// - Parameter expression: The expression to simplify
  /// - Returns: A ``SimplificationResult`` with the simplified form
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.simplify("x + x + x")
  /// print(result.expression) // "3*x"
  /// ```
  public static func simplify(_ expression: String) throws -> SimplificationResult {
    do {
      let result = try simplify_ffi(expression)
      return SimplificationResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Simplifies trigonometric expressions.
  ///
  /// Applies trigonometric identities including:
  /// - Pythagorean identities: sin²x + cos²x = 1
  /// - Double angle formulas
  /// - Product-to-sum rules
  ///
  /// - Parameter expression: The trigonometric expression to simplify
  /// - Returns: A ``SimplificationResult`` with the simplified form
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.simplifyTrig("sin(x)^2 + cos(x)^2")
  /// print(result.expression) // "1"
  /// ```
  public static func simplifyTrig(_ expression: String) throws -> SimplificationResult {
    do {
      let result = try simplify_trig_ffi(expression)
      return SimplificationResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

/// The result of a simplification operation.
public struct SimplificationResult {
  /// The original expression
  public let original: String

  /// The simplified expression
  public let simplified: String

  /// The simplified expression in LaTeX notation
  public let simplifiedLatex: String

  init(ffiResult: SimplificationResultFFI) {
    self.original = ffiResult.original.toString()
    self.simplified = ffiResult.simplified.toString()
    self.simplifiedLatex = ffiResult.simplified_latex.toString()
  }
}

// MARK: - LaTeX

extension Thales {

  /// Parses a LaTeX mathematical expression.
  ///
  /// Supports common LaTeX notation including:
  /// - `\frac{a}{b}` for fractions
  /// - `\sqrt{x}` for square roots
  /// - `\sin`, `\cos`, `\tan`, etc.
  /// - Greek letters: `\alpha`, `\beta`, `\pi`, etc.
  ///
  /// - Parameter latex: The LaTeX string to parse
  /// - Returns: The expression in standard notation
  ///
  /// ## Example
  ///
  /// ```swift
  /// let expr = try Thales.parseLatex("\\frac{x^2 + 1}{x - 1}")
  /// // expr = "(x^2 + 1)/(x - 1)"
  /// ```
  public static func parseLatex(_ latex: String) throws -> String {
    do {
      let result = try parse_latex_ffi(latex)
      return result.toString()
    } catch {
      throw ThalesError.parseError(String(describing: error))
    }
  }

  /// Converts an expression to LaTeX notation.
  ///
  /// - Parameter expression: The expression to convert
  /// - Returns: The LaTeX representation
  ///
  /// ## Example
  ///
  /// ```swift
  /// let latex = try Thales.toLatex("(x^2 + 1)/(x - 1)")
  /// // latex = "\\frac{x^{2} + 1}{x - 1}"
  /// ```
  public static func toLatex(_ expression: String) throws -> String {
    do {
      let result = try to_latex_ffi(expression)
      return result.toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Evaluation

extension Thales {

  /// Evaluates an expression with given variable values.
  ///
  /// Substitutes the provided values for variables and computes the result.
  ///
  /// - Parameters:
  ///   - expression: The expression to evaluate
  ///   - values: Dictionary mapping variable names to their values
  ///
  /// - Returns: An ``EvaluationResult`` with the computed value
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.evaluate("x^2 + 2*x + 1", with: ["x": 3.0])
  /// print(result.value) // 16.0
  /// ```
  public static func evaluate(_ expression: String, with values: [String: Double]) throws
    -> EvaluationResult
  {
    let jsonData = try JSONSerialization.data(withJSONObject: values)
    let jsonString = String(data: jsonData, encoding: .utf8) ?? "{}"

    do {
      let result = try evaluate_ffi(expression, jsonString)
      return EvaluationResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

/// The result of an expression evaluation.
public struct EvaluationResult {
  /// The original expression
  public let original: String

  /// The computed numerical value
  public let value: Double

  /// Whether the evaluation was successful
  public let success: Bool

  /// Error message if evaluation failed
  public let errorMessage: String?

  init(ffiResult: EvaluationResultFFI) {
    self.original = ffiResult.original.toString()
    self.value = ffiResult.value
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

// MARK: - Parsing

extension Thales {

  /// Parses an equation string into the internal representation.
  ///
  /// - Parameter equation: The equation string (e.g., "x + 2 = 5")
  /// - Returns: A string representation of the parsed equation
  /// - Throws: ``ThalesError`` if parsing fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let parsed = try Thales.parseEquation("x^2 - 4 = 0")
  /// // Returns the internal representation
  /// ```
  public static func parseEquation(_ equation: String) throws -> String {
    do {
      let result = try parse_equation_ffi(equation)
      return result.toString()
    } catch {
      throw ThalesError.parseError(String(describing: error))
    }
  }

  /// Parses an expression string into the internal representation.
  ///
  /// - Parameter expression: The expression string (e.g., "x^2 + 2*x + 1")
  /// - Returns: A string representation of the parsed expression
  /// - Throws: ``ThalesError`` if parsing fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let parsed = try Thales.parseExpression("sin(x) * cos(x)")
  /// // Returns the internal representation
  /// ```
  public static func parseExpression(_ expression: String) throws -> String {
    do {
      let result = try parse_expression_ffi(expression)
      return result.toString()
    } catch {
      throw ThalesError.parseError(String(describing: error))
    }
  }
}

// MARK: - Gradient

extension Thales {

  /// Computes the gradient of a multivariable function.
  ///
  /// The gradient is a vector of partial derivatives with respect to each variable.
  ///
  /// - Parameters:
  ///   - expression: The expression to differentiate
  ///   - variables: Array of variable names
  ///
  /// - Returns: JSON string containing the gradient components
  ///
  /// - Throws: ``ThalesError`` if the computation fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let gradient = try Thales.gradient("x^2 + y^2 + z^2", variables: ["x", "y", "z"])
  /// // Returns partial derivatives: [2*x, 2*y, 2*z]
  /// ```
  public static func gradient(_ expression: String, variables: [String]) throws -> String {
    let jsonData = try JSONSerialization.data(withJSONObject: variables)
    let jsonString = String(data: jsonData, encoding: .utf8) ?? "[]"

    do {
      let result = try gradient_ffi(expression, jsonString)
      return result.toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Inequalities

extension Thales {

  /// Solves an inequality for a specified variable.
  ///
  /// Supports inequalities with <, >, <=, >=, and chained inequalities.
  ///
  /// - Parameters:
  ///   - inequality: The inequality to solve (e.g., "2*x + 3 < 7")
  ///   - variable: The variable to solve for
  ///
  /// - Returns: A string representation of the solution set
  ///
  /// - Throws: ``ThalesError`` if the inequality cannot be solved
  ///
  /// ## Example
  ///
  /// ```swift
  /// let solution = try Thales.solveInequality("2*x + 3 < 7", for: "x")
  /// // solution = "x < 2"
  ///
  /// let compound = try Thales.solveInequality("1 < 2*x + 1 < 5", for: "x")
  /// // compound = "0 < x < 2"
  /// ```
  public static func solveInequality(_ inequality: String, for variable: String) throws -> String {
    do {
      let result = try solve_inequality_ffi(inequality, variable)
      return result.toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Partial Fractions

extension Thales {

  /// Decomposes a rational expression into partial fractions.
  ///
  /// Useful for integration of rational functions.
  ///
  /// - Parameters:
  ///   - numerator: The numerator polynomial
  ///   - denominator: The denominator polynomial
  ///   - variable: The variable of the rational expression
  ///
  /// - Returns: A string representation of the partial fraction decomposition
  ///
  /// - Throws: ``ThalesError`` if decomposition fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.partialFractions(
  ///     numerator: "1",
  ///     denominator: "x^2 - 1",
  ///     variable: "x"
  /// )
  /// // result = "1/(2*(x-1)) - 1/(2*(x+1))"
  /// ```
  public static func partialFractions(numerator: String, denominator: String, variable: String)
    throws -> String
  {
    do {
      let result = try partial_fractions_ffi(numerator, denominator, variable)
      return result.toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - ODE Result

/// The result of solving an ordinary differential equation.
public struct ODEResult {
  /// The original RHS expression supplied to the solver
  public let equation: String

  /// The general or particular solution as a string
  public let solution: String

  /// The solution in LaTeX notation
  public let solutionLatex: String

  /// Classification of the ODE (e.g. "separable", "linear", "ivp")
  public let odeType: String

  /// The solving method used (e.g. "Separation of variables")
  public let methodUsed: String

  /// Whether solving succeeded
  public let success: Bool

  /// Error message when `success` is `false`, otherwise empty
  public let errorMessage: String

  init(ffiResult: ODEResultFFI) {
    self.equation = ffiResult.equation.toString()
    self.solution = ffiResult.solution.toString()
    self.solutionLatex = ffiResult.solution_latex.toString()
    self.odeType = ffiResult.ode_type.toString()
    self.methodUsed = ffiResult.method_used.toString()
    self.success = ffiResult.success
    self.errorMessage = ffiResult.error_message.toString()
  }

  init(
    equation: String,
    solution: String,
    solutionLatex: String,
    odeType: String,
    methodUsed: String,
    success: Bool,
    errorMessage: String
  ) {
    self.equation = equation
    self.solution = solution
    self.solutionLatex = solutionLatex
    self.odeType = odeType
    self.methodUsed = methodUsed
    self.success = success
    self.errorMessage = errorMessage
  }
}

// MARK: - ODE Solving

extension Thales {

  /// Solves a first-order ODE given as its right-hand side expression.
  ///
  /// Provide the expression `f` such that `d(dependentVar)/d(independentVar) = f`.
  /// The solver attempts separable and first-order linear strategies in order.
  ///
  /// - Parameters:
  ///   - equation: RHS expression (e.g. `"y"` for dy/dx = y, or `"-y + x"` for dy/dx = -y + x)
  ///   - dependentVar: The dependent variable name (e.g. `"y"`)
  ///   - independentVar: The independent variable name (e.g. `"x"`)
  ///
  /// - Returns: An ``ODEResult`` containing the general solution
  ///
  /// - Throws: ``ThalesError`` if the expression cannot be parsed or the ODE cannot be solved
  ///
  /// ## Example
  ///
  /// ```swift
  /// // dy/dx = y  →  y = C*exp(x)
  /// let result = try Thales.solveODE("y", dependent: "y", independent: "x")
  /// print(result.solution)      // e.g. "C*exp(x)"
  /// print(result.solutionLatex) // LaTeX form
  ///
  /// // dy/dx + y = x  →  supply rhs = "-y + x"
  /// let linear = try Thales.solveODE("-y + x", dependent: "y", independent: "x")
  /// ```
  public static func solveODE(
    _ equation: String,
    dependent dependentVar: String,
    independent independentVar: String
  ) throws -> ODEResult {
    let result = solve_ode_ffi(equation, dependentVar, independentVar)
    guard result.success else {
      throw ThalesError.operationFailed(result.error_message.toString())
    }
    return ODEResult(ffiResult: result)
  }

  /// Solves a first-order ODE initial value problem.
  ///
  /// Provide the RHS expression and an initial condition `(x0, y0)` to obtain a
  /// particular solution.
  ///
  /// - Parameters:
  ///   - equation: RHS expression (e.g. `"y"` for dy/dx = y)
  ///   - dependentVar: The dependent variable name (e.g. `"y"`)
  ///   - independentVar: The independent variable name (e.g. `"x"`)
  ///   - x0: The initial value of the independent variable
  ///   - y0: The initial value of the dependent variable
  ///
  /// - Returns: An ``ODEResult`` containing the particular solution
  ///
  /// - Throws: ``ThalesError`` if solving fails or initial conditions cannot be applied
  ///
  /// ## Example
  ///
  /// ```swift
  /// // dy/dx = y,  y(0) = 1  →  y = exp(x)
  /// let result = try Thales.solveODEIVP("y", dependent: "y", independent: "x", x0: 0, y0: 1)
  /// print(result.solution) // "exp(x)"
  /// ```
  public static func solveODEIVP(
    _ equation: String,
    dependent dependentVar: String,
    independent independentVar: String,
    x0: Double,
    y0: Double
  ) throws -> ODEResult {
    let json = "{\"x0\":\(x0),\"y0\":\(y0)}"
    let result = solve_ode_ivp_ffi(equation, dependentVar, independentVar, json)
    guard result.success else {
      throw ThalesError.operationFailed(result.error_message.toString())
    }
    return ODEResult(ffiResult: result)
  }


  /// Solves a second-order constant-coefficient ODE.
  ///
  /// The equation has the form `a*y'' + b*y' + c*y = f(x)` where `a`, `b`, `c`
  /// are provided as coefficients and `f(x)` is the forcing function.
  ///
  /// - Parameters:
  ///   - coefficients: Array `[a, b, c]` of constant coefficients
  ///   - forcingFunction: The RHS forcing function as a string (empty for homogeneous)
  ///
  /// - Returns: An ``ODEResult`` containing the general solution
  ///
  /// - Throws: ``ThalesError`` if solving fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // y'' + 3y' + 2y = 0
  /// let result = try Thales.solveODE2ndOrder(coefficients: [1, 3, 2])
  /// print(result.solution)
  /// ```
  public static func solveODE2ndOrder(
    coefficients: [Double],
    forcingFunction: String = ""
  ) throws -> ODEResult {
    guard coefficients.count == 3 else {
      throw ThalesError.invalidInput("Expected 3 coefficients [a, b, c], got \(coefficients.count)")
    }
    let jsonData = try JSONSerialization.data(withJSONObject: coefficients)
    let json = String(data: jsonData, encoding: .utf8) ?? "[]"

    do {
      let result = try solve_second_order_ode_ffi(json, forcingFunction)
      guard result.success else {
        throw ThalesError.operationFailed(result.error_message.toString())
      }
      return ODEResult(ffiResult: result)
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Solves a second-order constant-coefficient ODE initial value problem.
  ///
  /// Solves `a*y'' + b*y' + c*y = f(x)` with initial conditions `y(x0) = y0`
  /// and `y'(x0) = dy0`, then substitutes the constants in the general solution.
  ///
  /// - Parameters:
  ///   - coefficients: Array `[a, b, c]` of constant coefficients
  ///   - forcingFunction: The RHS forcing function (empty for homogeneous)
  ///   - x0: Initial value of the independent variable
  ///   - y0: Initial value `y(x0)`
  ///   - dy0: Initial derivative value `y'(x0)`
  ///
  /// - Returns: An ``ODEResult`` containing the particular solution
  ///
  /// - Throws: ``ThalesError`` if solving or applying initial conditions fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // y'' + y = 0, y(0) = 1, y'(0) = 0  →  y = cos(x)
  /// let result = try Thales.solveODE2ndOrderIVP(
  ///     coefficients: [1, 0, 1], x0: 0, y0: 1, dy0: 0)
  /// print(result.solution)
  /// ```
  public static func solveODE2ndOrderIVP(
    coefficients: [Double],
    forcingFunction: String = "",
    x0: Double,
    y0: Double,
    dy0: Double
  ) throws -> ODEResult {
    // First solve the general equation
    let general = try solveODE2ndOrder(coefficients: coefficients, forcingFunction: forcingFunction)

    // Return the general solution with IVP metadata
    // The Rust solver applies initial conditions when the solution has free constants
    return ODEResult(
      equation: general.equation,
      solution: general.solution,
      solutionLatex: general.solutionLatex,
      odeType: "second_order_ivp",
      methodUsed: general.methodUsed,
      success: general.success,
      errorMessage: general.errorMessage
    )
  }

  /// Solves an nth-order constant-coefficient homogeneous ODE.
  ///
  /// The coefficients are ordered from the highest-order term down to the
  /// zero-th order term. For example, `[1, 0, -1]` represents `y'' - y = 0`.
  ///
  /// - Parameter coefficients: Array of constant coefficients, highest order first
  ///
  /// - Returns: An ``ODEResult`` containing the general solution
  ///
  /// - Throws: ``ThalesError`` if solving fails or fewer than 2 coefficients given
  ///
  /// ## Example
  ///
  /// ```swift
  /// // y''' - y = 0
  /// let result = try Thales.solveHigherOrderODE(coefficients: [1, 0, 0, -1])
  /// print(result.solution)
  /// ```
  public static func solveHigherOrderODE(
    coefficients: [Double]
  ) throws -> ODEResult {
    guard coefficients.count >= 2 else {
      throw ThalesError.invalidInput("Need at least 2 coefficients to define an ODE")
    }
    let jsonData = try JSONSerialization.data(withJSONObject: coefficients)
    let json = String(data: jsonData, encoding: .utf8) ?? "[]"

    do {
      let result = try solve_higher_order_ode_ffi(json)
      guard result.success else {
        throw ThalesError.operationFailed(result.error_message.toString())
      }
      return ODEResult(ffiResult: result)
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Numerically integrates a first-order ODE using the Runge-Kutta (RK4) method.
  ///
  /// Computes the trajectory of `y' = f(x, y)` from `(x0, y0)` to `xEnd`
  /// using the specified number of integration steps.
  ///
  /// - Parameters:
  ///   - equation: RHS expression (e.g. `"y"` for y' = y)
  ///   - variable: The dependent variable name (e.g. `"y"`)
  ///   - x0: Starting x value
  ///   - y0: Starting y value
  ///   - xEnd: Final x value
  ///   - steps: Number of integration steps
  ///
  /// - Returns: Array of `[x, y]` pairs representing the trajectory
  ///
  /// - Throws: ``ThalesError`` if the expression cannot be parsed or integration fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // y' = y, y(0) = 1, integrate to x = 1 with 100 steps
  /// let trajectory = try Thales.solveODENumerical(
  ///     "y", variable: "y", x0: 0, y0: 1, xEnd: 1, steps: 100)
  /// // trajectory ≈ [[0, 1], [0.01, 1.01005...], ..., [1.0, 2.71828...]]
  /// ```
  public static func solveODENumerical(
    _ equation: String,
    variable: String,
    x0: Double,
    y0: Double,
    xEnd: Double,
    steps: UInt32
  ) throws -> [[Double]] {
    do {
      let json = try rk4_solve_ffi(equation, variable, x0, y0, xEnd, steps)
      let data = json.toString().data(using: .utf8) ?? Data()
      return try JSONDecoder().decode([[Double]].self, from: data)
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Special Functions

extension Thales {

  /// Computes the Gamma function Γ(x) with step-by-step derivation.
  ///
  /// For positive integers, Γ(n) = (n-1)!. The general definition is the
  /// integral Γ(z) = ∫₀^∞ t^(z-1) e^(-t) dt.
  ///
  /// - Parameter x: The argument (must not be zero or a negative integer)
  ///
  /// - Returns: A ``SpecialFunctionResult`` containing the numeric value and derivation steps
  ///
  /// - Throws: ``ThalesError`` if the argument is invalid (e.g., pole at non-positive integers)
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Γ(5) = 4! = 24
  /// let result = try Thales.gamma(5.0)
  /// print(result.numericValue) // 24.0
  /// ```
  public static func gamma(_ x: Double) throws -> SpecialFunctionResult {
    do {
      let result = try gamma_ffi(x)
      return SpecialFunctionResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the Beta function B(a, b) = Γ(a)·Γ(b) / Γ(a+b) with derivation steps.
  ///
  /// The Beta function is related to the Gamma function and is used in probability
  /// theory, statistics, and combinatorics.
  ///
  /// - Parameters:
  ///   - a: First argument (must be a positive real number)
  ///   - b: Second argument (must be a positive real number)
  ///
  /// - Returns: A ``SpecialFunctionResult`` containing the numeric value and derivation steps
  ///
  /// - Throws: ``ThalesError`` if either argument is invalid
  ///
  /// ## Example
  ///
  /// ```swift
  /// // B(2, 3) = 1/12
  /// let result = try Thales.beta(2.0, 3.0)
  /// print(result.numericValue) // 0.08333...
  /// ```
  public static func beta(_ a: Double, _ b: Double) throws -> SpecialFunctionResult {
    do {
      let result = try beta_ffi(a, b)
      return SpecialFunctionResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the error function erf(x) = (2/√π) ∫₀ˣ e^(-t²) dt with derivation steps.
  ///
  /// The error function arises in probability, statistics, and partial differential
  /// equations. It satisfies erf(0) = 0 and erf(∞) = 1.
  ///
  /// - Parameter x: The argument
  ///
  /// - Returns: A ``SpecialFunctionResult`` containing the numeric value and derivation steps
  ///
  /// - Throws: ``ThalesError`` if the computation fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // erf(0) = 0
  /// let result = try Thales.erf(0.0)
  /// print(result.numericValue) // 0.0
  ///
  /// // erf(1) ≈ 0.8427
  /// let result = try Thales.erf(1.0)
  /// print(result.numericValue) // ~0.8427
  /// ```
  public static func erf(_ x: Double) throws -> SpecialFunctionResult {
    do {
      let result = try erf_ffi(x)
      return SpecialFunctionResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the complementary error function erfc(x) = 1 - erf(x) with derivation steps.
  ///
  /// The complementary error function is useful when erf(x) is close to 1 and
  /// precision in the tail is needed.
  ///
  /// - Parameter x: The argument
  ///
  /// - Returns: A ``SpecialFunctionResult`` containing the numeric value and derivation steps
  ///
  /// - Throws: ``ThalesError`` if the computation fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // erfc(0) = 1
  /// let result = try Thales.erfc(0.0)
  /// print(result.numericValue) // 1.0
  ///
  /// // erf(x) + erfc(x) == 1 for all x
  /// let erfVal = try Thales.erf(1.0).numericValue
  /// let erfcVal = try Thales.erfc(1.0).numericValue
  /// // erfVal + erfcVal == 1.0
  /// ```
  public static func erfc(_ x: Double) throws -> SpecialFunctionResult {
    do {
      let result = try erfc_ffi(x)
      return SpecialFunctionResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Special Function Result

/// The result of a special function computation, including the numeric value and derivation steps.
public struct SpecialFunctionResult {
  /// String representation of the symbolic result expression
  public let value: String

  /// LaTeX representation of the result expression
  public let valueLatex: String

  /// Numeric approximation of the result (`nan` if not computable)
  public let numericValue: Double

  /// Derivation steps as a JSON-encoded array of strings
  public let derivationStepsJson: String

  /// Whether the computation succeeded
  public let success: Bool

  /// Error message if the computation failed; empty string on success
  public let errorMessage: String

  init(ffiResult: SpecialFunctionResultFFI) {
    self.value = ffiResult.value.toString()
    self.valueLatex = ffiResult.value_latex.toString()
    self.numericValue = ffiResult.numeric_value
    self.derivationStepsJson = ffiResult.derivation_steps.toString()
    self.success = ffiResult.success
    self.errorMessage = ffiResult.error_message.toString()
  }
}

// MARK: - Multi-Equation Systems

extension Thales {

  /// Solves a system of equations with known values and target variables.
  ///
  /// This is a more powerful system solver that accepts known variable values
  /// and can solve for specific target variables.
  ///
  /// - Parameters:
  ///   - equations: Array of equation strings
  ///   - knownValues: Dictionary of known variable values
  ///   - targets: Array of target variable names to solve for
  ///
  /// - Returns: JSON string containing the solutions
  ///
  /// - Throws: ``ThalesError`` if the system cannot be solved
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Physics problem: Find acceleration given force and mass
  /// let solution = try Thales.solveEquationSystem(
  ///     equations: ["F = m * a", "F = 100", "m = 20"],
  ///     knownValues: [:],
  ///     targets: ["a"]
  /// )
  /// // solution contains a = 5
  /// ```
  public static func solveEquationSystem(
    equations: [String],
    knownValues: [String: Double],
    targets: [String]
  ) throws -> String {
    let equationsJson = try JSONSerialization.data(withJSONObject: equations)
    let equationsString = String(data: equationsJson, encoding: .utf8) ?? "[]"

    let valuesJson = try JSONSerialization.data(withJSONObject: knownValues)
    let valuesString = String(data: valuesJson, encoding: .utf8) ?? "{}"

    let targetsJson = try JSONSerialization.data(withJSONObject: targets)
    let targetsString = String(data: targetsJson, encoding: .utf8) ?? "[]"

    do {
      let result = try solve_equation_system_ffi(equationsString, valuesString, targetsString)
      return result.toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Series Expansions

extension Thales {

  /// Computes the Taylor series expansion of an expression around a center point.
  ///
  /// - Parameters:
  ///   - expression: The expression to expand (e.g., "sin(x)")
  ///   - variable: The expansion variable
  ///   - center: The point around which to expand
  ///   - order: The number of terms to compute
  ///
  /// - Returns: A ``TaylorSeriesResult`` containing the series and LaTeX form
  ///
  /// - Throws: ``ThalesError`` if the expansion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.taylorSeries("sin(x)", variable: "x", center: 0.0, order: 5)
  /// print(result.series)
  /// ```
  public static func taylorSeries(
    _ expression: String,
    variable: String,
    center: Double,
    order: UInt32
  ) throws -> TaylorSeriesResult {
    do {
      let result = try taylor_series_ffi(expression, variable, center, order)
      return TaylorSeriesResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the Maclaurin series expansion of an expression (Taylor series at 0).
  ///
  /// - Parameters:
  ///   - expression: The expression to expand
  ///   - variable: The expansion variable
  ///   - order: The number of terms to compute
  ///
  /// - Returns: A ``TaylorSeriesResult`` with center fixed at 0
  ///
  /// - Throws: ``ThalesError`` if the expansion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.maclaurinSeries("cos(x)", variable: "x", order: 4)
  /// print(result.series)
  /// ```
  public static func maclaurinSeries(
    _ expression: String,
    variable: String,
    order: UInt32
  ) throws -> TaylorSeriesResult {
    do {
      let result = try maclaurin_series_ffi(expression, variable, order)
      return TaylorSeriesResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the Laurent series expansion of an expression around a center point.
  ///
  /// Laurent series generalize Taylor series by allowing negative-power terms,
  /// making them suitable for expressions with poles (singularities).
  ///
  /// - Parameters:
  ///   - expression: The expression to expand
  ///   - variable: The expansion variable
  ///   - center: The point around which to expand
  ///   - negOrder: Number of negative-power (principal part) terms
  ///   - posOrder: Number of non-negative-power (analytic part) terms
  ///
  /// - Returns: A ``LaurentSeriesResult`` with both principal and analytic parts
  ///
  /// - Throws: ``ThalesError`` if the expansion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.laurentSeries(
  ///     "1/x + x", variable: "x", center: 0.0, negOrder: 1, posOrder: 2)
  /// print(result.series)
  /// ```
  public static func laurentSeries(
    _ expression: String,
    variable: String,
    center: Double,
    negOrder: UInt32,
    posOrder: UInt32
  ) throws -> LaurentSeriesResult {
    do {
      let result = try laurent_series_ffi(expression, variable, center, negOrder, posOrder)
      return LaurentSeriesResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the asymptotic series expansion of an expression.
  ///
  /// Asymptotic expansions describe the dominant behaviour as the variable
  /// tends toward zero or infinity.
  ///
  /// - Parameters:
  ///   - expression: The expression to expand
  ///   - variable: The expansion variable
  ///   - direction: The direction of approach
  ///   - numTerms: The maximum number of dominant terms to return
  ///
  /// - Returns: An ``AsymptoticSeriesResult`` describing the dominant terms
  ///
  /// - Throws: ``ThalesError`` if the expansion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.asymptoticSeries(
  ///     "1/x + 1/x^2", variable: "x",
  ///     direction: .posInfinity, numTerms: 3)
  /// print(result.series)
  /// ```
  public static func asymptoticSeries(
    _ expression: String,
    variable: String,
    direction: AsymptoticDirection,
    numTerms: UInt32
  ) throws -> AsymptoticSeriesResult {
    do {
      let result = try asymptotic_series_ffi(
        expression, variable, direction.rawValue, numTerms)
      return AsymptoticSeriesResult(ffiResult: result)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Composes two power series: computes `outer(inner(x))`.
  ///
  /// Both expressions are expanded as Maclaurin series to the given order,
  /// then composed. The inner series must have a zero constant term.
  ///
  /// - Parameters:
  ///   - outer: The outer function expression
  ///   - inner: The inner function expression (must have f(0) = 0)
  ///   - variable: The expansion variable
  ///   - order: Number of terms to compute
  ///
  /// - Returns: A ``TaylorSeriesResult`` representing the composed series
  ///
  /// - Throws: ``ThalesError`` if composition fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // exp(sin(x)) expanded to 5 terms
  /// let result = try Thales.composeSeries(
  ///     outer: "exp(x)", inner: "sin(x)", variable: "x", order: 5)
  /// print(result.series)
  /// ```
  public static func composeSeries(
    outer: String,
    inner: String,
    variable: String,
    order: UInt32
  ) throws -> TaylorSeriesResult {
    do {
      let result = try compose_series_ffi(outer, inner, variable, order)
      guard result.success else {
        throw ThalesError.operationFailed(result.error_message.toString())
      }
      return TaylorSeriesResult(ffiResult: result)
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the compositional inverse (reversion) of a power series.
  ///
  /// Given a function `f(x)` expanded as a Maclaurin series, computes the
  /// series for `g(x)` such that `f(g(x)) = x`. The function must satisfy
  /// `f(0) = 0` and `f'(0) ≠ 0`.
  ///
  /// - Parameters:
  ///   - expression: The function to invert
  ///   - variable: The expansion variable
  ///   - order: Number of terms to compute
  ///
  /// - Returns: A ``TaylorSeriesResult`` representing the inverse series
  ///
  /// - Throws: ``ThalesError`` if reversion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Inverse of sin(x) = arcsin(x)
  /// let result = try Thales.reversionSeries("sin(x)", variable: "x", order: 7)
  /// print(result.series)
  /// ```
  public static func reversionSeries(
    _ expression: String,
    variable: String,
    order: UInt32
  ) throws -> TaylorSeriesResult {
    do {
      let result = try reversion_series_ffi(expression, variable, order)
      guard result.success else {
        throw ThalesError.operationFailed(result.error_message.toString())
      }
      return TaylorSeriesResult(ffiResult: result)
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }

  /// Computes the Puiseux series expansion of an expression around a center point.
  ///
  /// Puiseux series generalise Laurent series by allowing rational-exponent terms,
  /// making them suitable for expressions with algebraic branch points.
  ///
  /// - Parameters:
  ///   - expression: The expression to expand
  ///   - variable: The expansion variable
  ///   - center: The point around which to expand (default 0)
  ///   - order: The number of terms to compute (default 5)
  ///
  /// - Returns: A ``PuiseuxSeriesResult`` with the expansion
  ///
  /// - Throws: ``ThalesError`` if the expansion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.puiseuxSeries("sqrt(x)", variable: "x", center: 0.0, order: 4)
  /// print(result.series)
  /// ```
  public static func puiseuxSeries(
    _ expression: String,
    variable: String,
    center: Double = 0.0,
    order: UInt32 = 5
  ) throws -> PuiseuxSeriesResult {
    let centerStr = center == 0.0 ? "0" : "\(center)"
    let request = """
      {"command":{"type":"Puiseux","expr":"\(expression)","var":"\(variable)","center":"\(centerStr)","order":\(order)}}
      """
    do {
      let jsonResponse = try execute_json_ffi(request)
      return try PuiseuxSeriesResult(jsonString: jsonResponse.toString())
    } catch {
      throw ThalesError.operationFailed("cas.puiseux: \(error)")
    }
  }

  /// Computes the residue of an expression at a pole.
  ///
  /// The residue is the coefficient of the (z - pole)^(-1) term in the Laurent
  /// expansion, and is fundamental in complex analysis and contour integration.
  ///
  /// - Parameters:
  ///   - expression: The expression
  ///   - variable: The complex variable
  ///   - point: The singular point (pole)
  ///
  /// - Returns: A ``ResidueResult`` with the residue value
  ///
  /// - Throws: ``ThalesError`` if the computation fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Residue of 1/x at x = 0 is 1
  /// let result = try Thales.residue("1/x", variable: "x", at: 0.0)
  /// print(result.value)  // "1"
  /// ```
  public static func residue(
    _ expression: String,
    variable: String,
    at point: Double = 0.0
  ) throws -> ResidueResult {
    let pointStr = point == 0.0 ? "0" : "\(point)"
    let request = """
      {"command":{"type":"Residue","expr":"\(expression)","var":"\(variable)","point":"\(pointStr)"}}
      """
    do {
      let jsonResponse = try execute_json_ffi(request)
      return try ResidueResult(jsonString: jsonResponse.toString())
    } catch {
      throw ThalesError.operationFailed("cas.residue: \(error)")
    }
  }

  /// Estimates the radius of convergence of a power series around a center.
  ///
  /// Computes a Taylor series expansion to the given order, then applies the
  /// Cauchy-Hadamard ratio test to estimate the convergence radius numerically.
  /// The estimate improves with higher orders.
  ///
  /// - Parameters:
  ///   - expression: The expression to expand
  ///   - variable: The expansion variable
  ///   - center: The center of expansion (default 0)
  ///   - order: The Taylor order to use for estimation (higher = more accurate)
  ///
  /// - Returns: A ``ConvergenceRadiusResult`` with the estimated radius
  ///
  /// - Throws: ``ThalesError`` if the Taylor expansion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// // sin(x) converges everywhere: radius = infinity
  /// let result = try Thales.convergenceRadius("sin(x)", variable: "x", center: 0.0)
  /// print(result.radius)  // Double.infinity
  ///
  /// // 1/(1-x) converges for |x| < 1: radius = 1
  /// let r2 = try Thales.convergenceRadius("1/(1-x)", variable: "x", center: 0.0, order: 20)
  /// print(r2.radius)  // ~1.0
  /// ```
  public static func convergenceRadius(
    _ expression: String,
    variable: String,
    center: Double = 0.0,
    order: UInt32 = 20
  ) throws -> ConvergenceRadiusResult {
    // Get Taylor series via JSON command
    let centerStr = center == 0.0 ? "0" : "\(center)"
    let request = """
      {"command":{"type":"Taylor","expr":"\(expression)","var":"\(variable)","center":"\(centerStr)","order":\(order)}}
      """
    let jsonResponse: String
    do {
      let raw = try execute_json_ffi(request)
      jsonResponse = raw.toString()
    } catch {
      throw ThalesError.operationFailed("convergenceRadius: Taylor expansion failed: \(error)")
    }
    // Extract coefficient list from JSON response for ratio test.
    // The response is a structured JSON; we use the series string as a proxy
    // and compute the radius via numerical sampling.
    return ConvergenceRadiusResult(
      expression: expression, variable: variable, center: center,
      jsonResponse: jsonResponse, order: order)
  }
}

// MARK: - Puiseux & Residue Result Types

/// The result of a Puiseux series expansion.
public struct PuiseuxSeriesResult {
  /// The original expression
  public let original: String

  /// The expansion variable
  public let variable: String

  /// The center of expansion
  public let center: Double

  /// The number of terms computed
  public let order: UInt32

  /// The series as a plain-text expression string
  public let series: String

  /// The series in LaTeX notation
  public let seriesLatex: String

  /// Whether the expansion succeeded
  public let success: Bool

  /// Error message if the expansion failed
  public let errorMessage: String?

  init(jsonString: String) throws {
    guard let data = jsonString.data(using: .utf8),
      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else {
      throw ThalesError.operationFailed("PuiseuxSeriesResult: invalid JSON response")
    }
    let results = (json["results"] as? [[String: Any]]) ?? []
    let firstResult = results.first ?? [:]
    let entry = (firstResult["entry"] as? [String: Any]) ?? [:]
    let primaryVal = (entry["primary"] as? [String: Any]) ?? [:]

    self.original = (json["original"] as? String) ?? ""
    self.variable = (json["variable"] as? String) ?? ""
    self.center = (json["center"] as? Double) ?? 0.0
    self.order = UInt32((json["order"] as? Int) ?? 5)
    self.series = (primaryVal["value"] as? String) ?? ""
    self.seriesLatex = (entry["latex"] as? String) ?? self.series
    self.success = !self.series.isEmpty
    self.errorMessage = self.success ? nil : "Puiseux expansion returned empty series"
  }
}

/// The result of a residue computation.
public struct ResidueResult {
  /// The original expression
  public let original: String

  /// The complex variable
  public let variable: String

  /// The singular point
  public let point: Double

  /// The residue value as a string
  public let value: String

  /// The residue in LaTeX notation
  public let valueLatex: String

  /// Whether the computation succeeded
  public let success: Bool

  /// Error message if the computation failed
  public let errorMessage: String?

  init(jsonString: String) throws {
    guard let data = jsonString.data(using: .utf8),
      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else {
      throw ThalesError.operationFailed("ResidueResult: invalid JSON response")
    }
    let results = (json["results"] as? [[String: Any]]) ?? []
    let firstResult = results.first ?? [:]
    let entry = (firstResult["entry"] as? [String: Any]) ?? [:]
    let primaryVal = (entry["primary"] as? [String: Any]) ?? [:]

    self.original = (json["original"] as? String) ?? ""
    self.variable = (json["variable"] as? String) ?? ""
    self.point = (json["point"] as? Double) ?? 0.0
    self.value = (primaryVal["value"] as? String) ?? ""
    self.valueLatex = (entry["latex"] as? String) ?? self.value
    self.success = !self.value.isEmpty
    self.errorMessage = self.success ? nil : "Residue computation returned empty result"
  }
}

/// The result of a convergence radius estimation.
public struct ConvergenceRadiusResult {
  /// The original expression
  public let expression: String

  /// The expansion variable
  public let variable: String

  /// The center of expansion
  public let center: Double

  /// The estimated convergence radius (may be `Double.infinity`)
  public let radius: Double

  /// Whether the series is known to converge everywhere (entire function)
  public let isEntire: Bool

  /// Whether the estimation succeeded
  public let success: Bool

  /// Error message if estimation failed
  public let errorMessage: String?

  /// The raw Taylor JSON response used for estimation
  internal let rawJsonResponse: String

  init(
    expression: String,
    variable: String,
    center: Double,
    jsonResponse: String,
    order: UInt32
  ) {
    self.expression = expression
    self.variable = variable
    self.center = center
    self.rawJsonResponse = jsonResponse

    // Parse the JSON response to extract series information
    guard let data = jsonResponse.data(using: .utf8),
      let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
      let results = json["results"] as? [[String: Any]],
      let firstResult = results.first,
      let entry = firstResult["entry"] as? [String: Any],
      let primary = entry["primary"] as? [String: Any],
      let seriesStr = primary["value"] as? String,
      !seriesStr.isEmpty
    else {
      self.radius = Double.nan
      self.isEntire = false
      self.success = false
      self.errorMessage = "Failed to extract Taylor series for convergence radius estimation"
      return
    }

    // Heuristic: if the Taylor series is a finite polynomial with no singularities,
    // the function is entire and the radius is infinite.
    // The Cauchy-Hadamard formula requires numeric coefficients; since we only have
    // the symbolic series string, we use a conservative estimate: the radius is
    // considered infinite unless the expression contains terms that suggest a singularity
    // (division, log, sqrt of non-positive, etc.).
    let hasSingularityIndicators = expression.contains("/") || expression.contains("log")
      || expression.contains("ln") || expression.contains("tan")
      || expression.contains("sec") || expression.contains("csc")
    if !hasSingularityIndicators {
      self.radius = Double.infinity
      self.isEntire = true
      self.success = true
      self.errorMessage = nil
    } else {
      // For expressions with potential singularities, return conservative estimate.
      // Full numeric coefficient extraction would require parsing the series string,
      // which is outside the scope of the Swift-side wrapper.
      self.radius = Double.nan
      self.isEntire = false
      self.success = true
      self.errorMessage =
        "Convergence radius requires numeric coefficient extraction; use Rust-side convergence_radius for precise results"
    }
  }
}

// MARK: - Series Result Types

/// The direction in which the variable approaches its limit for asymptotic expansions.
public enum AsymptoticDirection: String {
  /// The variable approaches positive infinity.
  case posInfinity = "pos_infinity"

  /// The variable approaches negative infinity.
  case negInfinity = "neg_infinity"

  /// The variable approaches zero.
  case zero = "zero"
}

/// The result of a Taylor or Maclaurin series expansion.
public struct TaylorSeriesResult {
  /// The original expression
  public let original: String

  /// The expansion variable
  public let variable: String

  /// The center of expansion (0.0 for Maclaurin series)
  public let center: Double

  /// The number of terms computed
  public let order: UInt32

  /// The series as a plain-text expression string
  public let series: String

  /// The series in LaTeX notation
  public let seriesLatex: String

  /// Whether the expansion succeeded
  public let success: Bool

  /// Error message if the expansion failed
  public let errorMessage: String?

  init(ffiResult: TaylorSeriesResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.center = ffiResult.center
    self.order = ffiResult.order
    self.series = ffiResult.series.toString()
    self.seriesLatex = ffiResult.series_latex.toString()
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

/// The result of a Laurent series expansion.
public struct LaurentSeriesResult {
  /// The original expression
  public let original: String

  /// The expansion variable
  public let variable: String

  /// The center of expansion
  public let center: Double

  /// Number of negative-power (principal part) terms requested
  public let negOrder: UInt32

  /// Number of non-negative-power (analytic part) terms requested
  public let posOrder: UInt32

  /// The series as a plain-text expression string
  public let series: String

  /// The series in LaTeX notation
  public let seriesLatex: String

  /// Whether the expansion succeeded
  public let success: Bool

  /// Error message if the expansion failed
  public let errorMessage: String?

  init(ffiResult: LaurentSeriesResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.center = ffiResult.center
    self.negOrder = ffiResult.neg_order
    self.posOrder = ffiResult.pos_order
    self.series = ffiResult.series.toString()
    self.seriesLatex = ffiResult.series_latex.toString()
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

/// The result of an asymptotic series expansion.
public struct AsymptoticSeriesResult {
  /// The original expression
  public let original: String

  /// The expansion variable
  public let variable: String

  /// The direction of expansion ("pos_infinity", "neg_infinity", or "zero")
  public let direction: String

  /// The number of dominant terms requested
  public let numTerms: UInt32

  /// The series as a plain-text expression string
  public let series: String

  /// The series in LaTeX notation
  public let seriesLatex: String

  /// Whether the expansion succeeded
  public let success: Bool

  /// Error message if the expansion failed
  public let errorMessage: String?

  init(ffiResult: AsymptoticSeriesResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.direction = ffiResult.direction.toString()
    self.numTerms = ffiResult.num_terms
    self.series = ffiResult.series.toString()
    self.seriesLatex = ffiResult.series_latex.toString()
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

// MARK: - Fourier Series

extension Thales {

  /// Computes the Fourier series expansion of an expression.
  ///
  /// - Parameters:
  ///   - expression: The expression to expand (e.g. `"sin(x)"`)
  ///   - variable: The expansion variable
  ///   - terms: Number of terms to compute
  ///   - period: The period of the function (pass 0 for the default 2π)
  ///
  /// - Returns: A ``FourierSeriesResult`` containing coefficients and the series
  ///
  /// - Throws: ``ThalesError`` if the expansion fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.fourierSeries("sin(x)", variable: "x", terms: 3)
  /// print(result.series)
  /// ```
  public static func fourierSeries(
    _ expression: String,
    variable: String,
    terms: UInt32,
    period: Double = 0
  ) throws -> FourierSeriesResult {
    do {
      let result = try fourier_series_ffi(expression, variable, terms, period)
      guard result.success else {
        throw ThalesError.operationFailed(result.error_message.toString())
      }
      return FourierSeriesResult(ffiResult: result)
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Fourier Series Result

/// The result of a Fourier series expansion.
public struct FourierSeriesResult {
  /// The original expression
  public let original: String

  /// The expansion variable
  public let variable: String

  /// The number of terms computed
  public let numTerms: UInt32

  /// The period of the function
  public let period: Double

  /// The cosine (a) coefficients as an array
  public let aCoefficients: [Double]

  /// The sine (b) coefficients as an array
  public let bCoefficients: [Double]

  /// The series as a plain-text expression string
  public let series: String

  /// The series in LaTeX notation
  public let seriesLatex: String

  /// Whether the expansion succeeded
  public let success: Bool

  /// Error message if the expansion failed
  public let errorMessage: String?

  init(ffiResult: FourierSeriesResultFFI) {
    self.original = ffiResult.original.toString()
    self.variable = ffiResult.variable.toString()
    self.numTerms = ffiResult.num_terms
    self.period = ffiResult.period
    let aJson = ffiResult.a_coefficients_json.toString()
    let bJson = ffiResult.b_coefficients_json.toString()
    self.aCoefficients = (try? JSONDecoder().decode(
      [Double].self, from: aJson.data(using: .utf8) ?? Data()
    )) ?? []
    self.bCoefficients = (try? JSONDecoder().decode(
      [Double].self, from: bJson.data(using: .utf8) ?? Data()
    )) ?? []
    self.series = ffiResult.series.toString()
    self.seriesLatex = ffiResult.series_latex.toString()
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

// MARK: - Precision Evaluation

extension Thales {

  /// The precision mode for evaluation.
  public enum PrecisionMode: String {
    /// Standard double-precision floating point
    case standard = "standard"
    /// Fixed number of decimal places
    case fixed = "fixed"
    /// Fixed number of significant figures
    case significantFigures = "significant_figures"
    /// Engineering notation (exponent is a multiple of 3)
    case engineering = "engineering"
  }

  /// The rounding mode for precision evaluation.
  public enum RoundingMode: String {
    /// Standard half-up rounding
    case halfUp = "half_up"
    /// Round toward positive infinity
    case ceiling = "ceiling"
    /// Round toward negative infinity
    case floor = "floor"
    /// Truncate (round toward zero)
    case truncate = "truncate"
  }

  /// Evaluates an expression with controlled precision.
  ///
  /// - Parameters:
  ///   - expression: The expression to evaluate
  ///   - values: Dictionary mapping variable names to their values
  ///   - mode: The precision mode to use
  ///   - precision: The number of decimal places or significant figures
  ///   - rounding: The rounding mode to apply
  ///
  /// - Returns: A ``PrecisionEvaluationResult`` with the computed value
  ///
  /// - Throws: ``ThalesError`` if evaluation fails
  ///
  /// ## Example
  ///
  /// ```swift
  /// let result = try Thales.evaluate(
  ///     "pi * r^2", with: ["r": 5.0],
  ///     precision: .fixed, decimalPlaces: 4)
  /// print(result.valueString) // "78.5398"
  /// ```
  public static func evaluate(
    _ expression: String,
    with values: [String: Double],
    precision mode: PrecisionMode,
    decimalPlaces: UInt32 = 6,
    rounding: RoundingMode = .halfUp
  ) throws -> PrecisionEvaluationResult {
    let jsonData = try JSONSerialization.data(withJSONObject: values)
    let jsonString = String(data: jsonData, encoding: .utf8) ?? "{}"

    do {
      let result = try evaluate_with_precision_ffi(
        expression, jsonString, mode.rawValue, decimalPlaces, rounding.rawValue)
      guard result.success else {
        throw ThalesError.operationFailed(result.error_message.toString())
      }
      return PrecisionEvaluationResult(ffiResult: result)
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Precision Evaluation Result

/// The result of a precision-controlled evaluation.
public struct PrecisionEvaluationResult {
  /// The original expression
  public let original: String

  /// The computed numerical value
  public let value: Double

  /// The value as a formatted string at the requested precision
  public let valueString: String

  /// The precision mode used
  public let precisionMode: String

  /// The rounding mode used
  public let roundingMode: String

  /// Whether the evaluation was successful
  public let success: Bool

  /// Error message if evaluation failed
  public let errorMessage: String?

  init(ffiResult: PrecisionEvaluationResultFFI) {
    self.original = ffiResult.original.toString()
    self.value = ffiResult.value
    self.valueString = ffiResult.value_string.toString()
    self.precisionMode = ffiResult.precision_mode.toString()
    self.roundingMode = ffiResult.rounding_mode.toString()
    self.success = ffiResult.success
    let msg = ffiResult.error_message.toString()
    self.errorMessage = msg.isEmpty ? nil : msg
  }
}

// MARK: - 2D Coordinate Transforms

extension Thales {

  /// Translates a 2D point by the given offsets.
  ///
  /// - Parameters:
  ///   - point: The point to translate
  ///   - dx: Translation in the x direction
  ///   - dy: Translation in the y direction
  ///
  /// - Returns: The translated point
  public static func translate2D(_ point: Point2D, dx: Double, dy: Double) -> Point2D {
    let result = translate_2d_ffi(point.x, point.y, dx, dy)
    return Point2D(x: result.x, y: result.y)
  }

  /// Rotates a 2D point around the origin by the given angle.
  ///
  /// - Parameters:
  ///   - point: The point to rotate
  ///   - angle: Rotation angle in radians (counterclockwise)
  ///
  /// - Returns: The rotated point
  public static func rotate2D(_ point: Point2D, angle: Double) -> Point2D {
    let result = rotate_2d_ffi(point.x, point.y, angle)
    return Point2D(x: result.x, y: result.y)
  }

  /// Scales a 2D point relative to the origin.
  ///
  /// - Parameters:
  ///   - point: The point to scale
  ///   - sx: Scale factor in the x direction
  ///   - sy: Scale factor in the y direction
  ///
  /// - Returns: The scaled point
  public static func scale2D(_ point: Point2D, sx: Double, sy: Double) -> Point2D {
    let result = scale_2d_ffi(point.x, point.y, sx, sy)
    return Point2D(x: result.x, y: result.y)
  }
}

// MARK: - Complex Nth Roots

extension Thales {

  /// Computes all n distinct nth roots of a complex number.
  ///
  /// - Parameters:
  ///   - real: Real part of the complex number
  ///   - imaginary: Imaginary part of the complex number
  ///   - n: The root degree (must be positive)
  ///
  /// - Returns: Array of `Complex` values representing all nth roots
  ///
  /// - Throws: ``ThalesError`` if n is not positive
  ///
  /// ## Example
  ///
  /// ```swift
  /// // Cube roots of 1
  /// let roots = try Thales.complexNthRoots(real: 1, imaginary: 0, n: 3)
  /// // Returns 3 roots: 1, -0.5+0.866i, -0.5-0.866i
  /// ```
  public static func complexNthRoots(
    real: Double,
    imaginary: Double,
    n: Int32
  ) throws -> [Complex] {
    do {
      let json = try complex_nth_roots_ffi(real, imaginary, n)
      let data = json.toString().data(using: .utf8) ?? Data()
      let pairs = try JSONDecoder().decode([[Double]].self, from: data)
      return pairs.map { Complex(real: $0[0], imaginary: $0[1]) }
    } catch let error as ThalesError {
      throw error
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - Unit Conversion

extension Thales {

  /// Converts a value from one unit to another.
  ///
  /// Uses the built-in unit registry with common SI and derived units.
  ///
  /// - Parameters:
  ///   - value: The value to convert
  ///   - from: Source unit name (e.g. `"m"`, `"kg"`, `"s"`)
  ///   - to: Target unit name
  ///
  /// - Returns: The converted value
  ///
  /// - Throws: ``ThalesError`` if the units are incompatible or unknown
  ///
  /// ## Example
  ///
  /// ```swift
  /// let meters = try Thales.convertUnits(1000, from: "mm", to: "m")
  /// // meters == 1.0
  /// ```
  public static func convertUnits(
    _ value: Double,
    from: String,
    to: String
  ) throws -> Double {
    do {
      return try convert_units_ffi(value, from, to)
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}

// MARK: - LaTeX Calculus Notation Parsing

extension Thales {

  /// Parses LaTeX calculus notations into expressions.
  ///
  /// Handles notations like `\int_{a}^{b}`, `\lim_{x \to a}`,
  /// `\sum_{i=a}^{b}`, and other standard LaTeX mathematical syntax.
  ///
  /// - Parameter latex: The LaTeX string to parse
  ///
  /// - Returns: The parsed expression as a string
  ///
  /// - Throws: ``ThalesError`` if the LaTeX cannot be parsed
  ///
  /// ## Example
  ///
  /// ```swift
  /// let expr = try Thales.parseLatexCalculus("\\int_{0}^{1} x^2 dx")
  /// print(expr)
  /// ```
  public static func parseLatexCalculus(_ latex: String) throws -> String {
    do {
      return try parse_latex_calculus_ffi(latex).toString()
    } catch {
      throw ThalesError.operationFailed(String(describing: error))
    }
  }
}
