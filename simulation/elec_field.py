import numpy as np


class UniformField:
    def __init__(self, unit_vec=np.array([0,0,1])):
        self.unit_vec = unit_vec
    def eval_voltage(self, x, y, z):
        voltage = (self.unit_vec[0]*x+self.unit_vec[1]*y+self.unit_vec[2]*z)##  a field of 1 mV/mm
        return voltage ## mV
