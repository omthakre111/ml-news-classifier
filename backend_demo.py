from fastapi import FastAPI
from pydantic import BaseModel


app=FastAPI()

@app.get("/hello")
def home():
    return {"message" : "Hello World"}

class Numbers(BaseModel):
    a: int
    b: int

@app.post("/add")
def add(numbers: Numbers):
    result = numbers.a + numbers.b
    return {"result": result}

@app.post("/multiply")
def multiply(numbers :Numbers):
    result =numbers.a*numbers.b
    return{"result": result}

@app.post("/sub")
def subtract(numbers:Numbers):
    result=numbers.a-numbers.b
    return {"result": result}

