import torch
import torch.nn as nn
import matplotlib.pyplot as plt
def dm01():
    linear=nn.Linear(5,3)
    nn.init.uniform_(linear.weight)
    nn.init.uniform_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)
def dm02():
    linear=nn.Linear(5,3)
    nn.init.constant_(linear.weight,3)
    nn.init.constant_(linear.bias,3)
    print(linear.weight.data)
    print(linear.bias.data)
def dm03():
    linear=nn.Linear(5,3)
    nn.init.normal_(linear.weight)
    nn.init.normal_(linear.bias)
    print(linear.weight.data)
    print(linear.bias.data)


def dm04():
    linear=nn.Linear(5,3)
    nn.init.kaiming_normal_(linear.weight,)
    print(linear.weight.data)
def dm05():
    linear=nn.Linear(5,3)
    nn.init.kaiming_uniform_(linear.weight)
    print(linear.weight.data)
    
if __name__ == '__main__':
    dm04()
    print("---"*50)
    dm05()