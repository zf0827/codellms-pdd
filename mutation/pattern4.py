# coding: utf-8
"""
Module name: pattern4.py
Pattern recognition: Equality comparison statements (e.g., x == y)
Perturbation strategy: Convert original equality comparison statements to equivalent form using 'not' and '!='.
    Original form:
        x == y
    Modified form:
        not (x != y)
Usage:
    This module is primarily called by the perturbation framework (e.g., mutaor3.py) via the `apply_perturbation_equality_to_not_in_equality` function.
    When called, it requires the AST root node of the Python code to be perturbed and a `threshold_ratio` parameter.
    `threshold_ratio` (0.0 to 1.0) controls the proportion of qualifying comparison statements that are actually perturbed.
    For example, `threshold_ratio = 0.5` means approximately half of the qualifying comparison statements will be modified.
    Internally uses `EqualityToNotInEqualityTransformer` (an `ast.NodeTransformer` subclass) to perform the actual AST transformation.
    Important potential caveat:
    This transformation relies on the compared objects' `__eq__` and `__ne__` methods following the standard logical relationship,
    i.e., `(obj1 == obj2)` is logically equivalent to `not (obj1 != obj2)`.
    If a class customizes `__eq__` and `__ne__` methods and they don't follow this relationship
    (e.g., `obj1 != obj2` implementation is not `not (obj1 == obj2)`),
    then this transformation may change the original code's semantics. This strategy primarily applies to objects
    whose comparison behavior conforms to Python standard conventions. Additionally, this strategy only applies
    to simple, non-chained comparisons like `a == b`, not to chained comparisons like `a == b == c`.
"""
import ast
import random

class EqualityToNotInEqualityTransformer(ast.NodeTransformer):
    """
    AST transformer for modifying selected '==' comparison operations to 'not (!=)'.
    Original: x == y
    Modified: not (x != y)
    """
    def __init__(self, nodes_to_transform):
        super().__init__()
        self.nodes_to_transform = set(nodes_to_transform)

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        # Ensure this is a node we want to transform, and it's a single comparison operation (like a == b, not a == b == c)
        # And the operator is ast.Eq
        if node in self.nodes_to_transform and \
           len(node.ops) == 1 and \
           isinstance(node.ops[0], ast.Eq) and \
           len(node.comparators) == 1:

            original_left = node.left
            original_comparator = node.comparators[0]

            # 1. Create internal 'x != y' comparison node
            # We need to ensure the original node's child nodes (left, comparators[0]) are correctly passed
            # And their context (ctx) should be ast.Load(), which is usually default in comparisons
            not_eq_compare_node = ast.Compare(
                left=original_left,  # Original left operand
                ops=[ast.NotEq()],   # Operator becomes NotEq
                comparators=[original_comparator] # Original right operand
            )
            # Copy location info from original comparison node to new internal comparison node
            ast.copy_location(not_eq_compare_node, node)

            # 2. Create 'not (...)' unary operation node
            new_unary_op_node = ast.UnaryOp(
                op=ast.Not(),
                operand=not_eq_compare_node
            )
            # Set the location info of the entire new expression (UnaryOp) to be the same as the original '==' expression
            ast.copy_location(new_unary_op_node, node)

            # Recursively fill in source location attributes that may be missing from all newly created nodes and their child nodes
            return ast.fix_missing_locations(new_unary_op_node)

        # For nodes not being transformed or Compare nodes that don't meet conditions, continue visiting their child nodes
        # So the transformer can handle other possible transformations in nested structures
        return self.generic_visit(node)

def apply_perturbation_equality_to_not_in_equality(ast_root: ast.AST, threshold_ratio: float = 1.0) -> ast.AST:
    """
    Apply "equality boolean expression equivalent replacement (x == y  ->  not (x != y))" perturbation strategy.

    Important potential caveat:
    This transformation relies on the compared objects' `__eq__` and `__ne__` methods following the standard logical relationship,
    i.e., `(obj1 == obj2)` is logically equivalent to `not (obj1 != obj2)`.
    If a class customizes `__eq__` and `__ne__` methods and they don't follow this relationship
    (e.g., `obj1 != obj2` implementation is not `not (obj1 == obj2)`),
    then this transformation may change the original code's semantics. This strategy primarily applies to objects
    whose comparison behavior conforms to Python standard conventions.

    Args:
        ast_root: Root node of the AST to transform.
        threshold_ratio (float): Proportion of identified qualifying 'Compare' statements to perturb (0.0 to 1.0).
                                 1.0 means perturb all, 0.5 means perturb 50%, etc.

    Returns:
        Modified AST root node.
    """
    candidate_compare_nodes = []
    for node in ast.walk(ast_root):
        if isinstance(node, ast.Compare):
            # Filter conditions:
            # 1. Only one operator (ops list length is 1)
            # 2. That operator is ast.Eq (==)
            # 3. Only one comparison object (comparators list length is 1)
            #    This excludes chained comparisons a == b == c
            if len(node.ops) == 1 and \
               isinstance(node.ops[0], ast.Eq) and \
               len(node.comparators) == 1:
                candidate_compare_nodes.append(node)

    if not candidate_compare_nodes:
        return ast_root # No '==' comparison statements to perturb

    num_to_perturb = int(len(candidate_compare_nodes) * threshold_ratio)

    nodes_to_actually_transform = []
    if num_to_perturb > 0:
        # random.sample's k parameter must be non-negative and not larger than population
        actual_k = min(num_to_perturb, len(candidate_compare_nodes))
        if actual_k > 0 :
            nodes_to_actually_transform = random.sample(candidate_compare_nodes, actual_k)

    if not nodes_to_actually_transform:
        return ast_root # No nodes selected for perturbation

    transformer = EqualityToNotInEqualityTransformer(nodes_to_transform=nodes_to_actually_transform)
    modified_ast = transformer.visit(ast_root) # visit returns modified root node

    # Ensure all nodes in the entire modified AST have location info
    return ast.fix_missing_locations(modified_ast) 

def count_perturbation_candidates(ast_root):
    count = 0
    for node in ast.walk(ast_root):
        if isinstance(node, ast.Compare):
            if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq) and len(node.comparators) == 1:
                count += 1
    return count 