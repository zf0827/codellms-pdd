import ast

class NodeFinder(ast.NodeVisitor):
    def __init__(self, node_type_to_find):
        self.node_type_to_find = node_type_to_find
        self.found_nodes = []
        super().__init__()

    def visit(self, node):
        # hasattr is a simple way to check if it's an AST node we care about
        if hasattr(node, 'lineno') and isinstance(node, self.node_type_to_find):
            self.found_nodes.append(node)
        super().visit(node) 

    def find(self, ast_root):
        self.found_nodes = []  
        self.visit(ast_root)
        return self.found_nodes 