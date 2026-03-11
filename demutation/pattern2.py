# coding: utf-8
"""
Depattern 2: remove `and True` from if conditions.
"""
import ast


class RemoveAndTrueTransformer(ast.NodeTransformer):
    def visit_If(self, node: ast.If) -> ast.AST:
        node = self.generic_visit(node)
        node.test = _remove_and_true(node.test)
        return ast.fix_missing_locations(node)


def _remove_and_true(expr: ast.expr) -> ast.expr:
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        new_values = []
        for value in expr.values:
            value = _remove_and_true(value)
            if isinstance(value, ast.Constant) and value.value is True:
                continue
            new_values.append(value)
        if not new_values:
            replacement = ast.Constant(value=True)
            ast.copy_location(replacement, expr)
            return replacement
        if len(new_values) == 1:
            return new_values[0]
        expr.values = new_values
        return expr
    return expr


def apply_depattern_if_and_true(ast_root: ast.AST) -> ast.AST:
    transformer = RemoveAndTrueTransformer()
    modified_ast = transformer.visit(ast_root)
    return ast.fix_missing_locations(modified_ast)

