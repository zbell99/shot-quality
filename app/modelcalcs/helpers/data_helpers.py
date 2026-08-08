import math
import numpy as np
import pandas as pd

def slot_to_tracking_col_names(slot):
    """
    Maps a given slot number to the corresponding tracking column names for that slot.

    Parameters:
    slot (int): The slot number (1-5).

    Returns:
    tuple: A tuple containing the tracking column names for the given slot.
    """
    if slot < 1 or slot > 10:
        raise ValueError("Slot number must be between 1 and 10.")
    elif slot == 10:
        return (f'Player{slot}X', f'Player{slot}Y')
    else:
        return (f'Player0{slot}X', f'Player0{slot}Y')


def extract_player_coords(row, role, tracking_df):
    """Extract player X,Y coordinates for a specific shot and slot"""
    cols = slot_to_tracking_col_names(int(row[f'{role.capitalize()}Slot']))
    shot_data = tracking_df[tracking_df['ShotId'] == row['ShotId']]
    return pd.Series([shot_data[cols[0]].values[0], shot_data[cols[1]].values[0]])

# def calculate_angle_two_vectors(vector1, vector2):
#     """
#     Calculates the signed angle between two vectors.

#     Parameters:
#     vector1 (tuple): The first vector as ((x_start, y_start), (x_end, y_end)).
#     vector2 (tuple): The second vector as ((x_start, y_start), (x_end, y_end)).

#     Returns:
#     float: The signed angle in degrees between the two vectors. Positive if vector2 is counterclockwise from vector1, negative if clockwise.
#     """
#     # Calculate the direction vectors
#     v1_angle = calculate_angle(vector1)
#     v1_angle = correct_angle(v1_angle)
#     print(f"Vector 1 angle: {v1_angle}")
#     v2_angle = calculate_angle(vector2)
#     v2_angle = correct_angle(v2_angle)
#     print(f"Vector 2 angle: {v2_angle}")

#     approach_angle = v2_angle - v1_angle

#     def_start_shooter = vector_dist(vector1[0], vector2[0])
#     def_end_shooter = vector_dist(vector1[0], vector2[1])
#     def_start_basket = vector_dist(vector1[1], vector2[0])
#     def_end_basket = vector_dist(vector1[1], vector2[1])
#     print(f"Defender start distance from shooter line: {def_start_shooter}")
#     print(f"Defender end distance from shooter line: {def_end_shooter}")
#     print(f"Defender start distance from basket line: {def_start_basket}")
#     print(f"Defender end distance from basket line: {def_end_basket}")

#     print(f"Approach angle: {approach_angle}")
#     if def_end_basket < def_start_basket: # defender coming from behind
#         approach_angle += 180
#     if def_start_shooter < def_end_shooter: # defender is moving away from shooter
#         approach_angle = -approach_angle
    

#     return approach_angle


# def correct_angle(angle):
#     """
#     Corrects the angle to be within the range of -180 to 180 degrees.

#     Parameters:
#     angle (float): The angle in degrees to correct.

#     Returns:
#     float: The corrected angle within the range of -180 to 180 degrees.
#     """
#     if angle > 90: 
#         angle = abs(angle - 180)
#     return abs(angle)


# def vector_dist(point1, point2):
#     """
#     Calculates the Euclidean distance between two points.

#     Parameters:
#     point1 (tuple): The first point as (x, y).
#     point2 (tuple): The second point as (x, y).

#     Returns:
#     float: The Euclidean distance between the two points.
#     """
#     return math.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)

# def calculate_angle(vector):
#     """
#     Calculates the angle of a vector defined by start and end points.

#     Parameters:
#     vector (tuple): The vector as ((x_start, y_start), (x_end, y_end)).

#     Returns:
#     float: The angle in degrees of the vector from the horizontal axis.
#     """
#     start = vector[0]
#     end = vector[1]
#     delta_x = end[0] - start[0]
#     delta_y = end[1] - start[1]
#     angle = math.degrees(math.atan2(delta_y, delta_x))
#     return angle

def calculate_angle_from_basket(point):
    """
    Calculates the angle from the basket to a given point on the court. 0 degrees is a horizontal line across the court, and 90 degrees is a vertical line. The angle is measured in degrees.

    Parameters:
    point (tuple): The (x, y) coordinates of the point.

    Returns:
    float: The angle in degrees from the basket to the point.
    """
    basket = (88.75, 25)  # Assuming basket is at (88.75, 25)
    delta_x = point[0] - basket[0]
    delta_y = abs(point[1] - basket[1]) #approaching from left or right doesn't matter, since we don't know if shooter is left or right handed, and assuming shots from left and right sides of basket can be treated equally.
    angle = math.degrees(math.atan2(delta_y, delta_x))
    return abs(angle - 180) #since basket in on the right side of court, most angles would be negative. We flip by 180 degrees to make it positive. 


def calculate_speed_from_distance_and_time(start, end, frames, hz=50):
    """
    Calculates speed given distance and time.

    Parameters:
    distance (float): The distance traveled.
    time (float): The time taken to travel the distance.

    Returns:
    float: The speed calculated as distance divided by time.
    """
    distance = math.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
    time = frames / hz
    speed = distance / time if time > 0 else 0
    return speed

# if __name__ == "__main__":
#     shooter = ((75, 25), (88.75, 25))
#     defender = ((80, 30), (75, 25))
#     angle = calculate_angle_two_vectors(shooter, defender)
#     print(f"The angle between {shooter} and {defender} is {angle:.2f} degrees.")