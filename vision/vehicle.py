
class Vehicle:

    def __init__(self, registration_number, vehicle_type):

        self.__registration_number = registration_number
        self.__vehicle_type = vehicle_type

    def get_registration_number(self):

        return self.__registration_number

    def get_vehicle_type(self):

        return self.__vehicle_type

    def display_details(self):

        return (
            f"Registration Number: {self.__registration_number}\n"
            f"Vehicle Type: {self.__vehicle_type}"
        )


class Car(Vehicle):

    def __init__(self, registration_number):

        super().__init__(
            registration_number,
            "Car"
        )

    def display_details(self):

        return (
            "VEHICLE DETAILS\n"
            "------------------\n"
            f"Registration Number: {self.get_registration_number()}\n"
            "Vehicle Type: Car\n"
            "Category: Four Wheeler"
        )


class Bike(Vehicle):

    def __init__(self, registration_number):

        super().__init__(
            registration_number,
            "Bike"
        )

    def display_details(self):

        return (
            "VEHICLE DETAILS\n"
            "------------------\n"
            f"Registration Number: {self.get_registration_number()}\n"
            "Vehicle Type: Bike\n"
            "Category: Two Wheeler"
        )
