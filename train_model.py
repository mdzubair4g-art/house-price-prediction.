import argparse, json
from house_price_utils import train_and_save
if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("--data"); p.add_argument("--skip-cv",action="store_true"); a=p.parse_args()
 result=train_and_save(a.data,not a.skip_cv)
 print("Held-out test results (INR lakhs):"); print(json.dumps(result,indent=2))
