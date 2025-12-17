import pandas as pd
import os
from loader import Parser

print(Parser(r"C:\Users\Andy\Desktop\self_driving_car_dataset_jungle\IMG\center_2022_04_10_12_44_27_913.jpg").clean())
# should print: IMG/center_123.jpg