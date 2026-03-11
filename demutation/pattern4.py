# coding: utf-8
"""
Depattern 4: convert `not (x != y)` back to `x == y`.
"""
import ast


class NotNeqToEqTransformer(ast.NodeTransformer):
    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        node = self.generic_visit(node)
        if not isinstance(node.op, ast.Not):
            return node
        if not isinstance(node.operand, ast.Compare):
            return node
        cmp_node = node.operand
        if len(cmp_node.ops) != 1 or len(cmp_node.comparators) != 1:
            return node
        if not isinstance(cmp_node.ops[0], ast.NotEq):
            return node

        new_cmp = ast.Compare(
            left=cmp_node.left,
            ops=[ast.Eq()],
            comparators=[cmp_node.comparators[0]],
        )
        ast.copy_location(new_cmp, node)
        return ast.fix_missing_locations(new_cmp)


def apply_depattern_not_neq(ast_root: ast.AST) -> ast.AST:
    transformer = NotNeqToEqTransformer()
    modified_ast = transformer.visit(ast_root)
    return ast.fix_missing_locations(modified_ast)

