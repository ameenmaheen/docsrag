from pydantic import BaseModel, ValidationError


class Point(BaseModel):
    x: int
    label: str | None = None

print(Point(x='3'))
print("-------------------------------------")

try:
    Point(x='abc')
except ValidationError as exc:
    print(exc.errors()[0]['msg'])

print("-------------------------------------")

try:
    Point(label='no X')
except ValidationError as exc:
    print(exc.errors()[0]['loc'],exc.errors()[0]['msg'])

print("-------------------------------------")

print(Point.model_json_schema())

print("-------------------------------------")
