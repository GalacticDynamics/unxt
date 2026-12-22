"""Built-in dimensions."""

__all__: tuple[str, ...] = ()

from unxt._src.dimensions import dimension

dimensionless = dimension("dimensionless")
length = dimension("length")
mass = dimension("mass")
time = dimension("time")
speed = dimension("speed")
angle = dimension("angle")
amount = dimension("amount of substance")
current = dimension("electrical current")
charge = dimension("electrical charge")
temperature = dimension("temperature")
luminous_intensity = dimension("luminous intensity")
