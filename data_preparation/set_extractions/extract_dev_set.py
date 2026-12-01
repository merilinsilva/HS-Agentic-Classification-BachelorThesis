'''
This script extracts a part of the silver set for prompt engineering.
It should extract around 250 samples and this in a stratified manner, meaning that it should represent the difference in
the amount of entries found in each material type.
'''

######IMPORTS
import shutil, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
#############

sample_size = 250
minimum_per_block = 30
overrepresented_material_types = ["components", "board", "paper"]
ids = set()

ROOT = Path(__file__).resolve().parents[2]  # repository root, derived from this file's location
target_loc = ROOT / "data/weidmann_SAP_final_data"
silver_df = pd.read_excel(ROOT / "data/weidmann_SAP_final_data/sap_silver_set.xlsx")

# I start with the first block, where I make sure that the material is one of those components 
choice = silver_df[silver_df["PH2 Text"].str.lower().isin(overrepresented_material_types)].copy()

# Here I get the chapters
chapters = choice["Most Common Code"].astype(str).str[:2]

# Next, I put each material in one of the chapter groups. The function checks if one of the conditions is true and if so it sets the value in the new column accordingly
# Otherwise, we get the default value "other"
choice["Material_Group"] = np.select([chapters == "48", chapters == "85"], ["48", "85"], "other")
choice["block"] = choice["PH2 Text"].str.lower() + " | chapter " + choice["Material_Group"]

sizes = choice["block"].value_counts()
print(f"The block sizes in the silver selection are: \n{sizes}")

# Now I make sure a minimum of that block is taken and that the rest is proportional to the block size
allocation_block = np.minimum(sizes, minimum_per_block)
remainder = sample_size - allocation_block.sum()
# If the remainder is less than 0 then the minimum per block times the block is larger than the sample size
if remainder < 0:
    raise IndexError("the minimum per block size x block is larger than the sample size")

# Now I fill the rest of the sample blocks left, after every main block received its minimum
while remainder > 0:
    space = sizes - allocation_block
    if space.sum() == 0:
        break
    # Here, I calculate the fraction of the remaining slots each block should get and I only count the blocks that aren't empty yet
    share = (sizes * (space > 0)) / (sizes * (space > 0)).sum()
    # Now I take the shares and turn them into whole numbers of extra development items per block
    extra = np.minimum(np.floor(share * remainder).astype(int), space)

    if extra.sum() == 0:
        extra = pd.Series(0, index=sizes.index)
        # Since the previous step gives each block the rounded down version of share x remainder, a few items might stay unassigned 
        # I sort the block from largest to smallest, then the index is taken of the first remainder block, so with 3 items left, the 3 largest block
        for s in share.sort_values(ascending=False).index[:remainder]:
            if space[s] > 0: # Here I check if the block has unsused materials so that as small block cannot be asked for more items than it contains
                extra[s] = 1 # This gives the block one more item

    allocation_block += extra
    remainder = sample_size - allocation_block.sum()


# Now I sample withing each block
parts = []

for block, n in allocation_block.items():
    part = choice[choice["block"] == block]
    parts.append(part.sample(n=int(n), random_state=42))
dev = pd.concat(parts)

# Now I reweight the sample results to the whole population (block size / sampled)
dev["weight"] = dev["block"].map(sizes / allocation_block)

# silver test set is silver set - development-sample
silver_test = silver_df[~silver_df["Material ID"].isin(dev["Material ID"])].copy()

# Here I display the new sizes
summary = pd.DataFrame({"silver_pool": sizes, "dev": allocation_block,
                        "dev_share_%": (100 * allocation_block / allocation_block.sum()).round(1),
                        "pool_share_%": (100 * sizes / sizes.sum()).round(1),
                        "weight": (sizes / allocation_block).round(2)})
summary.loc["Total"] = [sizes.sum(), allocation_block.sum(), 100.0, 100.0, np.nan]
print(summary)
print(f"Dev set:          {len(dev):,}")
print(f"Silver test set:  {len(silver_test):,}")
print(f"Overlap check:    {len(set(dev['Material ID']) & set(silver_test['Material ID']))} (must be 0)")

# Finally I save the new dev and silver set
def save_xlsx(df, path, text_cols):
    tmp = Path(tempfile.gettempdir()) / path.name
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="data")
        ws = writer.sheets["data"]
        for col_idx, col in enumerate(df.columns, start=1):
            if col in text_cols:
                for cell in next(ws.iter_cols(min_col=col_idx, max_col=col_idx, min_row=2)):
                    cell.number_format = "@"
    shutil.move(tmp, path)
    print(f"saved {len(df):,} rows to {path}")

text_cols = (["hs6_silver", "Most Common Code"]
             + [c for c in silver_df.columns if c.startswith("HTS_")])

save_xlsx(dev,         target_loc / "sap_silver_dev.xlsx",  text_cols)
save_xlsx(silver_test, target_loc / "sap_silver_test.xlsx", text_cols)
dev[["Material ID", "block", "weight"]].to_csv(target_loc  / "dev_ids.csv", index=False)

