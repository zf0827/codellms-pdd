# coding: utf-8
"""
Depattern 1: reverse two-step temp-variable assignment.

Mutation pattern1 transforms:
    x = expr
into:
    _p_temp_val_N = expr
    x = _p_temp_val_N

This module collapses that pair back to one assignment.
"""
import ast


TEMP_VAR_PREFIX = "_p_temp_val_"


def _is_temp_assign(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Assign):
        return False
    if len(stmt.targets) != 1:
        return False
    return isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id.startswith(TEMP_VAR_PREFIX)


def _is_forward_assign_from_temp(stmt: ast.stmt, temp_name: str) -> bool:
    if not isinstance(stmt, ast.Assign):
        return False
    if len(stmt.targets) != 1:
        return False
    return isinstance(stmt.value, ast.Name) and stmt.value.id == temp_name


def _process_stmt_list(stmts: list[ast.stmt]) -> list[ast.stmt]:
    processed = []
    for stmt in stmts:
        processed.append(_process_node(stmt))

    merged: list[ast.stmt] = []
    i = 0
    while i < len(processed):
        if i + 1 < len(processed) and _is_temp_assign(processed[i]):
            first = processed[i]
            second = processed[i + 1]
            temp_name = first.targets[0].id
            if _is_forward_assign_from_temp(second, temp_name):
                collapsed = ast.Assign(targets=second.targets, value=first.value)
                ast.copy_location(collapsed, second)
                merged.append(ast.fix_missing_locations(collapsed))
                i += 2
                continue
        merged.append(processed[i])
        i += 1
    return merged


def _process_node(node: ast.AST) -> ast.AST:
    for field_name, field_value in ast.iter_fields(node):
        if isinstance(field_value, list) and field_value and all(isinstance(x, ast.stmt) for x in field_value):
            setattr(node, field_name, _process_stmt_list(field_value))
        elif isinstance(field_value, ast.AST):
            setattr(node, field_name, _process_node(field_value))
    return node


def apply_depattern_assignment_temp_var(ast_root: ast.AST) -> ast.AST:
    """Apply depattern1 for all matching assignment pairs."""
    new_root = _process_node(ast_root)
    return ast.fix_missing_locations(new_root)

