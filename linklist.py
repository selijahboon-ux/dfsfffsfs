class Node:
    def __init__(self,data):
        self.data = data
        self.next = None
        
class LinkedList:
    def __init__(self):
        self.head = None
        
    def append(self,data):
        new_node = Node(data)
        if not self.head:
            self.head = new_node
            return
        else:
            new_node.next = self.head
            self.head = new_node
    
    def prepend(self,data):
        new_node = Node(data)
        new_node.next = self.head
        self.head = new_node
        
    def deleteNode(self,key):
        curr = self.head
        while curr and curr.data != key:
            curr = curr.next
        prev = None
        if curr and curr.data == key:
            prev = curr
            curr =  
        
        