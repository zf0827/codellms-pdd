# coding: utf-8
"""
Depattern 3:
1) Remove mutation-introduced debug print statements.
2) Unwrap try/except Exception: raise wrappers.
"""
import ast


def _is_mutation_debug_print(stmt: ast.Expr) -> bool:
    if not isinstance(stmt.value, ast.Call):
        return False
    call = stmt.value
    if not (isinstance(call.func, ast.Name) and call.func.id == "print"):
        return False
    if call.keywords:
        return False
    if len(call.args) != 1:
        return False

    arg = call.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value.startswith("DEBUG: ")
    if isinstance(arg, ast.JoinedStr) and arg.values:
        first = arg.values[0]
        return isinstance(first, ast.Constant) and isinstance(first.value, str) and first.value.startswith("DEBUG: ")
    return False


def _is_reraise_handler(handler: ast.ExceptHandler) -> bool:
    if handler.name is not None:
        return False
    if len(handler.body) != 1:
        return False
    raise_stmt = handler.body[0]
    if not isinstance(raise_stmt, ast.Raise):
        return False
    if raise_stmt.exc is not None or raise_stmt.cause is not None:
        return False
    if handler.type is None:
        return True
    return isinstance(handler.type, ast.Name) and handler.type.id == "Exception"


class Depattern3Transformer(ast.NodeTransformer):
    def visit_Expr(self, node: ast.Expr):
        node = self.generic_visit(node)
        if _is_mutation_debug_print(node):
            return None
        return node

    def visit_Try(self, node: ast.Try):
        node = self.generic_visit(node)
        if node.orelse or node.finalbody:
            return node
        if len(node.handlers) != 1:
            return node
        if not _is_reraise_handler(node.handlers[0]):
            return node
        return node.body


def apply_depattern_print_and_try(ast_root: ast.AST) -> ast.AST:
    transformer = Depattern3Transformer()
    modified_ast = transformer.visit(ast_root)
    return ast.fix_missing_locations(modified_ast)

