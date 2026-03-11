# coding: utf-8
"""
Module name: pattern1.py
Pattern recognition: Simple assignment statements (e.g., x = expression)
Perturbation strategy: Convert original simple assignment statements into two statements using temporary variables.
    Original form:
        x = expression
    Modified form:
        _p_temp_val_N = expression  # N is an incrementing unique number
        x = _p_temp_val_N
Usage:
    This module is primarily called by the perturbation framework (e.g., mutaor3.py) via the `apply_perturbation_assignment_temp_var` function.
    When called, it requires the AST root node of the Python code to be perturbed and a `threshold_ratio` parameter.
    `threshold_ratio` (0.0 to 1.0) controls the proportion of qualifying assignment statements that are actually perturbed.
    For example, `threshold_ratio = 0.5` means approximately half of the simple assignment statements will be modified.
    Internally uses `AssignmentToTempVarTransformer` (an `ast.NodeTransformer` subclass) to perform the actual AST transformation.
    Temporary variable names are automatically generated and guaranteed to be unique (within a single `apply_perturbation_assignment_temp_var` call,
    implemented through the Transformer instance's class variable `_temp_var_counter`).
    The counter can be reset via `AssignmentToTempVarTransformer.reset_counter()`, primarily for testing purposes.
"""
import ast
import random

class AssignmentToTempVarTransformer(ast.NodeTransformer):
    """
    An AST transformer that modifies selected 'Assign' statements to use temporary variables.
    Original: x = expression
    Modified:
        _p_temp_val_N = expression
        x = _p_temp_val_N
    """
    _temp_var_counter = 0  # Class variable for generating unique temporary variable name suffixes

    def __init__(self, nodes_to_transform):
        super().__init__()
        # Use set for fast lookup
        self.nodes_to_transform = set(nodes_to_transform)

    @classmethod
    def _generate_temp_var_name(cls):
        """Generate a unique temporary variable name."""
        cls._temp_var_counter += 1
        return f"_p_temp_val_{cls._temp_var_counter}"

    @classmethod
    def reset_counter(cls):
        """Reset the temporary variable counter (primarily for testing purposes)."""
        cls._temp_var_counter = 0

    def visit_Assign(self, node: ast.Assign) -> list[ast.AST] | ast.AST:
        """
        Visit Assign node.
        If the node is in self.nodes_to_transform and is a simple assignment,
        replace it with two assignment statements using temporary variables.
        """
        # Calling generic_visit first is not necessary since we either replace the node or return it as-is.
        # node = super().generic_visit(node) # Uncomment if child nodes need to be transformed first

        if node in self.nodes_to_transform:
            # Only handle simple assignments, e.g.: name = val, obj.attr = val, obj[item] = val
            # Don't handle complex assignments like tuple unpacking: a, b = 1, 2
            if len(node.targets) == 1: #  and isinstance(node.targets[0], (ast.Name, ast.Attribute, ast.Subscript)):
                                        # Checking target type can add robustness, but not explicitly required by user, so simplified for now

                temp_var_name = self._generate_temp_var_name()

                # 1. Create temporary variable assignment statement: _p_temp_val_N = original_expression
                #    Create ast.Name node for storing the temporary variable
                temp_name_store_node = ast.Name(id=temp_var_name, ctx=ast.Store())
                #    Try to copy location info from original target node to temporary variable name
                ast.copy_location(temp_name_store_node, node.targets[0])

                stmt1 = ast.Assign(
                    targets=[temp_name_store_node],
                    value=node.value  # Original expression
                )
                # New statement's location info based on original statement
                ast.copy_location(stmt1, node)


                # 2. Create original variable assignment statement: original_target = _p_temp_val_N
                #    Create ast.Name node for loading the temporary variable
                temp_name_load_node = ast.Name(id=temp_var_name, ctx=ast.Load())
                #    Location info also based on original target node
                ast.copy_location(temp_name_load_node, node.targets[0])

                stmt2 = ast.Assign(
                    targets=node.targets,  # Original assignment target
                    value=temp_name_load_node
                )
                # New statement's location info based on original statement
                ast.copy_location(stmt2, node)
                # ast.unparse will handle line numbers, typically stmt2's line number will be larger than stmt1's.
                # If more precise control is needed, can manually adjust stmt2.lineno = node.lineno + 1 (if single line)
                # But ast.fix_missing_locations usually handles this well.

                # Ensure all newly created nodes have complete source location info
                # This is important for ast.unparse
                ast.fix_missing_locations(stmt1) # Recursively fill stmt1 and its child nodes
                ast.fix_missing_locations(stmt2) # Recursively fill stmt2 and its child nodes

                # Return a list containing two new statements, replacing the original single Assign node
                return [stmt1, stmt2]
            else:
                # For complex assignments (like tuple unpacking) or non-selected nodes, don't transform,
                # and continue visiting their child nodes (if applicable).
                return self.generic_visit(node)

        return self.generic_visit(node)


def apply_perturbation_assignment_temp_var(ast_root: ast.AST, threshold_ratio: float = 1.0) -> ast.AST:
    """
    Apply "assignment statement -> temporary variable assignment" perturbation strategy.

    Args:
        ast_root: Root node of the AST to transform.
        threshold_ratio (float): Proportion of identified 'Assign' statements to perturb (0.0 to 1.0).
                                 1.0 means perturb all, 0.5 means perturb 50%, etc.

    Returns:
        Modified AST root node.
    """
    # 1. Collect all eligible ast.Assign candidate nodes
    candidate_assign_nodes = []
    for node in ast.walk(ast_root):
        if isinstance(node, ast.Assign):
            # Filter condition: simple assignment (targets length is 1)
            # This avoids perturbing unpacking assignments like a, b = 1, 2,
            # or more complex assignment targets that might need more complex handling logic.
            if len(node.targets) == 1: # and isinstance(node.targets[0], (ast.Name, ast.Attribute, ast.Subscript)):
                candidate_assign_nodes.append(node)

    if not candidate_assign_nodes:
        return ast_root # No assignment statements to perturb

    # 2. Determine number of nodes to perturb based on threshold_ratio
    num_to_perturb = int(len(candidate_assign_nodes) * threshold_ratio)

    # 3. Randomly select nodes from candidates to actually transform
    nodes_to_actually_transform = []
    if num_to_perturb > 0:
        # random.sample's k parameter must be non-negative and not larger than population
        actual_k = min(num_to_perturb, len(candidate_assign_nodes))
        if actual_k > 0 :
            nodes_to_actually_transform = random.sample(candidate_assign_nodes, actual_k)

    if not nodes_to_actually_transform:
        return ast_root # No nodes selected for perturbation

    # 4. Create and apply transformer
    # Note: If this function may be called multiple times in the same Python session,
    # and you want temporary variable names to be consecutive across these calls,
    # then AssignmentToTempVarTransformer._temp_var_counter should NOT be reset here.
    # If you want each call to start from _p_temp_val_1, then call:
    # AssignmentToTempVarTransformer.reset_counter()
    # Currently the framework re-parses on each perturb_python_code call, so the counter starts from the new transformer instance's class variable

    transformer = AssignmentToTempVarTransformer(nodes_to_transform=nodes_to_actually_transform)
    modified_ast = transformer.visit(ast_root)

    # Ensure all nodes in the entire modified AST have location info
    # The visit method returns the modified root node
    return ast.fix_missing_locations(modified_ast) 

def count_perturbation_candidates(ast_root):
    count = 0
    for node in ast.walk(ast_root):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            count += 1
    return count 