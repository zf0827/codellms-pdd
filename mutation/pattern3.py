# coding: utf-8
"""
Module name: pattern3.py

This module contains two independent perturbation strategies designed to modify Python code
by adding code segments that don't directly contribute to the original algorithm's computation.
These strategies are implemented through AST transformations and are called by external frameworks
(such as mutaor3.py) through their respective apply_perturbation_... functions.

--- Perturbation Strategy 1: Print Log ---
Pattern recognition: Single-target assignment statements.
    Includes simple assignments (e.g., `x = expression`) and annotated assignments (e.g., `x: int = expression`).
    Only considered when the assignment has a single clear target.

Perturbation strategy: Insert a `print` statement after selected single-target assignment statements
to output the assigned variable's name and value.
    Original form:
        target_variable = some_expression
        # or
        target_variable: type_hint = some_expression

    Modified form:
        target_variable = some_expression
        print(f"DEBUG: target_variable_name_str = {target_variable_name_str}")
        # or
        target_variable: type_hint = some_expression
        print(f"DEBUG: target_variable_name_str = {target_variable_name_str}")

Usage:
    - This strategy is primarily called by the perturbation framework via `apply_perturbation_print_log`.
    - Call parameters:
        - `ast_root (ast.AST)`: AST root node of the Python code to be perturbed.
        - `threshold_ratio (float)`: A float between 0.0 and 1.0 controlling the proportion
          of qualifying assignment statements that are actually perturbed.
          For example, `threshold_ratio = 0.5` means approximately half of qualifying
          assignment statements will have log printing added.
    - Internal implementation: Uses `PrintLogTransformer` (an `ast.NodeTransformer` subclass)
      to perform the actual AST transformation.
    - Note: The `print` statement format is `f"DEBUG: {variable_name_as_string} = {variable_name_as_string}"`.
      Getting `variable_name_as_string` for complex targets (like attribute or subscript access)
      will attempt to use `ast.unparse`.

--- Perturbation Strategy 2: Try-Except-Reraise Wrapper ---
Pattern recognition: Standalone function call statements.
    These are statements that appear directly as expression statements (`ast.Expr`)
    whose value is a function call (`ast.Call`).
    For example: `my_function(arg1, arg2)`, NOT the call in `result = my_function()`.

Perturbation strategy: Wrap selected standalone function call statements with a
`try...except Exception: raise` structure.
    The purpose of this operation is to introduce `try-except` blocks into the code structure
    without changing the original exception handling logic (since exceptions are immediately re-raised).

    Original form:
        module.some_function(param1, keyword_param=value)

    Modified form:
        try:
            module.some_function(param1, keyword_param=value)
        except Exception:
            raise

Usage:
    - This strategy is primarily called by the perturbation framework via `apply_perturbation_try_except_reraise`.
    - Call parameters:
        - `ast_root (ast.AST)`: AST root node of the Python code to be perturbed.
        - `threshold_ratio (float)`: A float between 0.0 and 1.0 controlling the proportion
          of qualifying standalone function call statements that are actually perturbed.
          For example, `threshold_ratio = 1.0` means all identified standalone function calls will be wrapped.
    - Internal implementation: Uses `TryExceptReraiseWrapperTransformer` (an `ast.NodeTransformer` subclass)
      to perform the actual AST transformation.
    - Effect: If the wrapped function call throws any exception inheriting from `Exception` during execution,
      that exception will be caught and then immediately re-raised by the `raise` statement in the same `except` block,
      allowing any external exception handling mechanisms to continue working as originally designed.
"""
import ast
import random

# --- Perturbation Strategy: Print Debug Log ---

class PrintLogTransformer(ast.NodeTransformer):
    """
    AST transformer that inserts a print statement for variable name and value after single-target assignment statements.
    Original:
        x = value
    Modified:
        x = value
        print(f"DEBUG: x = {x}")
    """
    def __init__(self, nodes_to_transform):
        super().__init__()
        self.nodes_to_transform = set(nodes_to_transform)

    def _create_print_statement(self, target_node: ast.AST) -> ast.Expr | None:
        """
        Create an AST node for a print(f"DEBUG: name = {name}") statement for the given assignment target.
        """
        if not isinstance(target_node, (ast.Name, ast.Attribute, ast.Subscript)):
            # For more complex assignment targets, directly unparsing may not be ideal or safe
            # For simplicity, we mainly focus on ast.Name, but try to unparse other simple cases
            try:
                target_name_str = ast.unparse(target_node)
            except Exception:
                return None # Cannot safely get name string

        elif isinstance(target_node, ast.Name):
            target_name_str = target_node.id
        else: # Attribute, Subscript
             try:
                target_name_str = ast.unparse(target_node)
             except Exception:
                return None


        # Create load node for print
        # Note: target_node itself is usually Store ctx, we need Load ctx
        if isinstance(target_node, ast.Name):
            load_target_node = ast.Name(id=target_node.id, ctx=ast.Load())
        elif isinstance(target_node, ast.Attribute):
            load_target_node = ast.Attribute(value=target_node.value, attr=target_node.attr, ctx=ast.Load())
        elif isinstance(target_node, ast.Subscript):
            load_target_node = ast.Subscript(value=target_node.value, slice=target_node.slice, ctx=ast.Load())
        else:
            return None # Unsupported target type, or cannot safely create load node

        ast.copy_location(load_target_node, target_node)

        # Build f-string: f"DEBUG: {target_name_str} = {load_target_node}"
        # 1. "DEBUG: "
        str_part_1 = ast.Constant(value=f"DEBUG: {target_name_str} = ")
        ast.copy_location(str_part_1, target_node)

        # 2. FormattedValue for the variable itself
        formatted_value = ast.FormattedValue(
            value=load_target_node,
            conversion=-1,  # no !s, !r, !a
            format_spec=None
        )
        ast.copy_location(formatted_value, target_node)

        joined_str = ast.JoinedStr(values=[str_part_1, formatted_value])
        ast.copy_location(joined_str, target_node)

        print_call = ast.Call(
            func=ast.Name(id='print', ctx=ast.Load()),
            args=[joined_str],
            keywords=[]
        )
        ast.copy_location(print_call, target_node)

        print_stmt = ast.Expr(value=print_call)
        ast.copy_location(print_stmt, target_node)

        return ast.fix_missing_locations(print_stmt)

    def visit_Assign(self, node: ast.Assign) -> list[ast.AST] | ast.AST:
        if node in self.nodes_to_transform and len(node.targets) == 1:
            # node.targets[0] is the assignment target
            print_stmt = self._create_print_statement(node.targets[0])
            if print_stmt:
                # Return original assignment statement and new print statement
                # fix_missing_locations ensures new nodes have location info
                return [node, ast.fix_missing_locations(print_stmt)]
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> list[ast.AST] | ast.AST:
        # AnnAssign: x: int = 10 (has value)
        if node in self.nodes_to_transform and node.value is not None:
            # node.target is the assignment target
            print_stmt = self._create_print_statement(node.target)
            if print_stmt:
                return [node, ast.fix_missing_locations(print_stmt)]
        return self.generic_visit(node)


def apply_perturbation_print_log(ast_root: ast.AST, threshold_ratio: float = 1.0) -> ast.AST:
    """
    Apply "print log" perturbation strategy.
    Insert print statements for variable name and value after single-target assignment statements.
    """
    candidate_nodes = []
    for node in ast.walk(ast_root):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            candidate_nodes.append(node)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            candidate_nodes.append(node)

    if not candidate_nodes:
        return ast_root

    num_to_perturb = int(len(candidate_nodes) * threshold_ratio)
    nodes_to_actually_transform = []
    if num_to_perturb > 0:
        actual_k = min(num_to_perturb, len(candidate_nodes))
        if actual_k > 0:
            nodes_to_actually_transform = random.sample(candidate_nodes, actual_k)
    
    if not nodes_to_actually_transform:
        return ast_root

    transformer = PrintLogTransformer(nodes_to_transform=nodes_to_actually_transform)
    modified_ast = transformer.visit(ast_root)
    return ast.fix_missing_locations(modified_ast)


# --- Perturbation Strategy: Add Try-Except-Reraise Wrapper ---

class TryExceptReraiseWrapperTransformer(ast.NodeTransformer):
    """
    AST transformer that wraps standalone function call statements with try...except Exception: raise structure.
    Original:
        func_call(args)
    Modified:
        try:
            func_call(args)
        except Exception:
            raise
    """
    def __init__(self, nodes_to_transform):
        super().__init__()
        self.nodes_to_transform = set(nodes_to_transform)

    def visit_Expr(self, node: ast.Expr) -> ast.AST:
        # Target is standalone function call, i.e., ast.Expr whose value is ast.Call
        if node in self.nodes_to_transform and isinstance(node.value, ast.Call):
            original_call_expr_stmt = node # This entire ast.Expr is the try block body

            # Create except handler: except Exception: raise
            except_handler = ast.ExceptHandler(
                type=ast.Name(id='Exception', ctx=ast.Load()),
                name=None, # no 'as e'
                body=[ast.Raise()] #  Re-raise the current exception
            )
            ast.copy_location(except_handler, original_call_expr_stmt)
            ast.copy_location(except_handler.type, original_call_expr_stmt) # type node
            ast.copy_location(except_handler.body[0], original_call_expr_stmt) # raise node

            # Create try node
            try_node = ast.Try(
                body=[original_call_expr_stmt],
                handlers=[except_handler],
                orelse=[],
                finalbody=[]
            )
            ast.copy_location(try_node, original_call_expr_stmt)

            # Ensure all newly created nodes have complete source location info
            return ast.fix_missing_locations(try_node)

        return self.generic_visit(node)


def apply_perturbation_try_except_reraise(ast_root: ast.AST, threshold_ratio: float = 1.0) -> ast.AST:
    """
    Apply "Try-Except-Reraise wrapper" perturbation strategy.
    Wrap standalone function call statements with try...except Exception: raise structure.
    """
    candidate_nodes = []
    for node in ast.walk(ast_root):
        # 寻找作为独立语句的函数调用
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            candidate_nodes.append(node)

    if not candidate_nodes:
        return ast_root

    num_to_perturb = int(len(candidate_nodes) * threshold_ratio)
    nodes_to_actually_transform = []
    if num_to_perturb > 0:
        actual_k = min(num_to_perturb, len(candidate_nodes))
        if actual_k > 0:
            nodes_to_actually_transform = random.sample(candidate_nodes, actual_k)
            
    if not nodes_to_actually_transform:
        return ast_root

    transformer = TryExceptReraiseWrapperTransformer(nodes_to_transform=nodes_to_actually_transform)
    modified_ast = transformer.visit(ast_root)
    return ast.fix_missing_locations(modified_ast) 
def count_perturbation_candidates_log(ast_root):
    count = 0
    for node in ast.walk(ast_root):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1) or (isinstance(node, ast.AnnAssign) and node.value is not None):
            count += 1
    return count

def count_perturbation_candidates_try(ast_root):
    count = 0
    for node in ast.walk(ast_root):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            count += 1
    return count