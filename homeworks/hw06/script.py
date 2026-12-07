import pandas as pd
csv_path = "homeworks/hw06/temperature_profile_0_ma.csv"

def main():
   df = pd.read_csv(csv_path)
   profile = df.loc[df["vtkValidPointMask"] == 1,
                    ["profile_depth_m", "temperature_C"]].sort_values("profile_depth_m")
   print(profile.iloc[[0, len(profile) // 2, -1]].to_string(index=False))
   
if __name__ == "__main__":
    main()