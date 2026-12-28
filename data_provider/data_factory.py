"""Data loaders adapted from CycleNet for the NSTime main experiments."""
from torch.utils.data import DataLoader

from data_provider.data_loader import (
    Dataset_Custom, Dataset_ETT_hour, Dataset_ETT_minute, Dataset_PEMS, Dataset_Solar,
)


data_dict = {
    "ETTh1": Dataset_ETT_hour,
    "ETTh2": Dataset_ETT_hour,
    "ETTm1": Dataset_ETT_minute,
    "ETTm2": Dataset_ETT_minute,
    "custom": Dataset_Custom,
    "Solar": Dataset_Solar,
    "PEMS": Dataset_PEMS,
}


def data_provider(args, flag):
    dataset = data_dict[args.data](
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=1,
        freq=args.freq,
        cycle=args.cycle,
    )
    
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=flag != "test",
        num_workers=args.num_workers,
        drop_last=flag != "test",
    )
