# coding: utf-8
"""
Module name: pattern2.py
Pattern recognition: IF statements (ast.If nodes)
Perturbation strategy: Modify original IF statement condition to 'condition and True'.
    Original form:
        if condition:
            ...
    Modified form:
        if condition and True:
            ...
Usage:
    This module is primarily called by the perturbation framework (e.g., mutaor3.py) via the `apply_perturbation_if_and_true` function.
    When called, it requires the AST root node of the Python code to be perturbed and a `threshold_ratio` parameter.
    `threshold_ratio` (0.0 to 1.0) controls the proportion of qualifying IF statements that are actually perturbed.
    For example, `threshold_ratio = 0.5` means approximately half of the IF statement conditions will be modified.
    Internally uses `IfConditionAndTrueTransformer` (an `ast.NodeTransformer` subclass) to perform the actual AST transformation.
    Helper class `NodeFinder` (defined in ast_utils.py, but this module uses its results directly) is used to find all candidate ast.If nodes.
"""
import ast
import random
from ast_utils import NodeFinder

# --- Perturbation Strategy: Mode 2 (If statement: if condition => if condition and True) ---

class IfConditionAndTrueTransformer(ast.NodeTransformer):
    """
    An AST transformer that modifies selected 'if' statement conditions to 'condition and True'.
    """
    def __init__(self, nodes_to_transform):
        super().__init__()
        # Use set for fast lookup
        self.nodes_to_transform = set(nodes_to_transform)

    def visit_If(self, node):
        original_node = node
        if original_node in self.nodes_to_transform:
            original_condition = original_node.test

            # Create 'True' constant node
            true_constant = ast.Constant(value=True)
            # Try to copy location info from original condition to new node
            ast.copy_location(true_constant, original_condition)

            # Create 'condition and True' AST node
            new_condition = ast.BoolOp(
                op=ast.And(),
                values=[original_condition, true_constant]
            )
            ast.copy_location(new_condition, original_condition)

            # Modify existing node
            node.test = new_condition

            # Ensure newly generated node parts have location info
            ast.fix_missing_locations(node)

        # Continue visiting child nodes whether or not current node was transformed
        return self.generic_visit(node)


def apply_perturbation_if_and_true(ast_root, threshold_ratio=1.0):
    """
    Apply "if condition => if condition and True" perturbation strategy.

    Args:
        ast_root: Root node of the AST to transform.
        threshold_ratio (float): Proportion of identified 'if' statements to perturb (0.0 to 1.0).
                                 1.0 means perturb all, 0.5 means perturb 50%, etc.

    Returns:
        Modified AST root node.
    """
    if_finder = NodeFinder(ast.If)
    candidate_if_nodes = if_finder.find(ast_root)

    if not candidate_if_nodes:
        return ast_root # No if statements to perturb

    # Determine number of nodes to perturb based on threshold
    num_to_perturb = int(len(candidate_if_nodes) * threshold_ratio)

    # Randomly select nodes from candidates to actually transform
    # random.sample ensures unique selections
    if num_to_perturb > 0 : # random.sample k must be non-negative and not larger than population
        nodes_to_actually_transform = random.sample(candidate_if_nodes, num_to_perturb)
    else:
        nodes_to_actually_transform = []


    if not nodes_to_actually_transform:
        return ast_root # No nodes selected for perturbation

    # Create and apply transformer
    transformer = IfConditionAndTrueTransformer(nodes_to_transform=nodes_to_actually_transform)
    modified_ast = transformer.visit(ast_root)

    # The visit method can return a new tree, or modify and return the original tree.
    # NodeTransformer typically returns a new tree or the modified same tree.
    # ast.fix_missing_locations ensures all newly created nodes have line numbers etc., which is important for subsequent unparse.
    return ast.fix_missing_locations(modified_ast) 

def count_perturbation_candidates(ast_root):
    count = 0
    for node in ast.walk(ast_root):
        if isinstance(node, ast.If):
            count += 1
    return count