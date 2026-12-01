import pandas as pd
from pathlib import Path

class logger():
    def __init__(self, folder_name, results_dir):

        self.folder_path = Path(folder_name)
        self.results_dir = results_dir
        self.log_path = self.results_dir/self.folder_path 
        self.log_path.mkdir(parents=True, exist_ok=True)

        self.state_df = pd.DataFrame(
            {
                'epoch': [],
                'train_loss' : [],
                'val_loss' : [],
                'val_acc': [],
                'val_macro_f1' : [],
                'val_weighted_f1': [],
                's/epoch': [],
                'lr': [],
                'batch_size' : [],
                'vram_use': [],
                'ram_use': []
                 }
        )

    def save(self):
        self.state_df.to_csv(self.log_path/Path('train_log.csv'))

    def update(self,update_dict):
        update_df = pd.DataFrame(update_dict)
        self.state_df = pd.concat([self.state_df,update_df],axis=0)
        self.save() 
        

    


