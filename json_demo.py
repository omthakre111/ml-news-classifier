import json
data={
    "test" : "India won the cricket final,",
    "expected" :"sport"
}

json_data=json.dumps(data)

print(json_data)
print(type(json_data))

python_data = json.loads(json_data)

print(type(python_data))
print(python_data["expected"])