import math
"""
Node结点类型,其中主要包含四类信息：
    第一，输入的结点
    第二，结点的操作
    第三，最终结果对该节点的梯度
    第四，该结点的值，即对输入的结点的值按照操作进行计算得到的值
"""
class Node():
    gobal_id = 0
    def __init__(self, op, inputs):
        self.inputs = inputs
        self.op = op
        self.grad = 0.0
        self.evaluate()
        self.id = Node.gobal_id
        Node.gobal_id += 1

    def inputs2values(self):
        values =[]
        for i in self.inputs:
            if isinstance(i, Node):
                i = i.value
            values.append(i)
        return values
            

    def evaluate(self):
        self.value = self.op.compute(self.inputs2values())

    def __repr__(self):
        return self.__str__()
    
    def __str__(self):
        return f"Node number: {self.id}, Node op: {self.op.name()}, Node values: {self.inputs2values()}, Node value: {self.value}, Node grad: {self.grad}\n"

# 所有操作的基类
class Op():
    def name(self):
        pass

    def compute(self):
        pass

    def gradient(self):
        pass

    def __call__(self):
        pass

# 加法操作
class Add(Op):
    def name(self):
        return "Add"
    
    def compute(self, values):
        return values[0] + values[1]
    
    def gradient(self, values, grad):
        return [grad, grad]
    
    def __call__(self, op1, op2):
        return Node(self, [op1, op2])

# 减法操作
class Sub(Op):
    def name(self):
        return "Sub"
    
    def compute(self, values):
        return values[0] - values[1]
    
    def gradient(self, values, grad):
        return [grad, -grad]
    
    def __call__(self, op1, op2):
        return Node(self, [op1, op2])
    
# 乘法操作
class Mul(Op):
    def name(self):
        return "Mul"
    
    def compute(self, values):
        return values[0] * values[1]
    
    def gradient(self, values, grad):
        return [values[1] * grad, values[0] * grad]

    def __call__(self, op1, op2):
        return Node(self, [op1, op2])


# 对数操作
class Ln(Op):
    def name(self):
        return "Ln"
    
    def compute(self, values):
        return math.log(values[0])
    
    def gradient(self, values, grad):
        return [(1.0 / values[0]) * grad]

    def __call__(self, op1):
        return Node(self, [op1])

# 正弦操作
class Sin(Op):
    def name(self):
        return "Sin"
    
    def compute(self, values):
        return math.sin(values[0])
    
    def gradient(self, values, grad):
        return [math.cos(values[0]) * grad]


    def __call__(self, op1):
        return Node(self, [op1])
    
# 恒等操作
class Identity(Op):
    def name(self):
        return "Indentity"
    
    def compute(self, values):
        return values[0]
    
    def gradient(self, values, grad):
        return [grad]
    
    def __call__(self, op1):
        return Node(self, [op1])
# 操作类
class execute():
    def __init__(self, root):
        self.root = root
        self.topolist = self.topological_sort()

    def topological_sort(self):
        NodeList = []
        tag = set()
        self.__dfs(self.root, NodeList, tag)
        return NodeList
    
    def __dfs(self, root, NodeList, tag):
        if not isinstance(root, Node):
            return
        for node in root.inputs:
            if node not in tag:
                self.__dfs(node, NodeList, tag)
        NodeList.append(root)
        tag.add(root)

    def run(self):
        print("Running result:\n")
        for node in self.topolist:
            node.evaluate()
            print(node)
    # 反向计算梯度   
    def grad(self):
        reverse_list = list(reversed(self.topolist))
        reverse_list[0].grad = 1.0
        for node in reverse_list:
            grads = node.op.gradient(node.inputs2values(), node.grad)
            for i, g in zip(node.inputs, grads):
                if isinstance(i, Node):
                    i.grad += g
        print("After autodiff:")
        for n in reverse_list:
            print(n)

# 测试，y=lnx1 + x1*x2 - sinx2

add, sub, mul, ln, sin, identity = Add(), Sub(), Mul(), Ln(), Sin(), Identity()
x1 = identity(2.0)
x2 = identity(1.0)
y = sub(add(ln(x1), mul(x1, x2)), sin(x2))
ex = execute(y)
ex.run()
ex.grad()

