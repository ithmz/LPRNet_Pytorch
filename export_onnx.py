# -*- coding: utf-8 -*-
'''
Export a trained LPRNet checkpoint to ONNX.
'''

import argparse

import torch

from data.load_data import CHARS
from model.LPRNet import build_lprnet


def get_parser():
    parser = argparse.ArgumentParser(description='Export LPRNet to ONNX')
    parser.add_argument('--pretrained_model', default='./weights/Final_LPRNet_model.pth', help='checkpoint to export')
    parser.add_argument('--output', default='./weights/lprnet.onnx', help='output ONNX path')
    parser.add_argument('--img_size', default=[94, 24], help='the image size (width, height)')
    parser.add_argument('--lpr_max_len', default=8, help='license plate number max length.')
    parser.add_argument('--dropout_rate', default=0, help='dropout rate.')
    parser.add_argument('--opset', default=11, type=int, help='ONNX opset version')
    return parser.parse_args()


def export_model(net, output, img_size=(94, 24), opset=11):
    net.eval()
    width, height = img_size
    dummy_input = torch.randn(1, 3, height, width)
    torch.onnx.export(
        net, dummy_input, output,
        input_names=['input'], output_names=['logits'],
        dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=opset,
    )
    return output


def export(pretrained_model, output, img_size, lpr_max_len, dropout_rate, opset):
    net = build_lprnet(lpr_max_len=lpr_max_len, phase=False,
                       class_num=len(CHARS), dropout_rate=dropout_rate)
    net.load_state_dict(torch.load(pretrained_model, map_location='cpu'))
    return export_model(net, output, img_size=img_size, opset=opset)


def main():
    args = get_parser()
    path = export(args.pretrained_model, args.output, args.img_size,
                  args.lpr_max_len, args.dropout_rate, args.opset)
    print('Exported ONNX model to {}'.format(path))


if __name__ == '__main__':
    main()
