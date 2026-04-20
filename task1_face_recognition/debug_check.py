import os

clustered_folder = r"F:\internship docs\face detection and rec\clustered_faces_hdbscan"
check_person = 16

person_folder = os.path.join(
    clustered_folder,
    f"person_{check_person:03d}"
)

print(f"Looking for: {person_folder}")
print(f"Does it exist? {os.path.exists(person_folder)}")

print(f"\nAll folders in clustered_faces_hdbscan:")
folders = os.listdir(clustered_folder)
for folder in folders:
    print(f"  - {folder}")

print(f"\nTotal folders: {len(folders)}")
print(f"Person folders: 0 to {len([f for f in folders if f.startswith('person_')])-1}")