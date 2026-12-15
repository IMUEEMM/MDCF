# -*-coding: utf-8 -*-

import numpy as np
import math


def get_torcr_sample(weights,
                     num_samples: int,
                     replacement: bool = True,
                     generator=None):
    
    import torch.utils.data as torch_utils
    sampler = torch_utils.sampler.WeightedRandomSampler(weights, len(weights))
    return sampler


def class_weight_to_sample_weight(labels_list: list, class_weight: dict):
    
    sample_weight = [0] * len(labels_list)
    for idx, name in enumerate(labels_list):
        sample_weight[idx] = class_weight[name]
    return sample_weight


def count_class_samples_nums(labels_list):
   
    count_class = {}
    for name in labels_list:
        try:
            count_class[name] += 1
        except Exception as e:
            count_class[name] = 1
    return count_class


def create_class_sample_weight_sklearn(labels_list: list, balanced='balanced', weight_type="class_weight"):
    
    import sklearn
    classes = np.unique(labels_list)
    weight_list = sklearn.utils.class_weight.compute_class_weight(balanced,
                                                                  classes,
                                                                  labels_list)
    if weight_type == "class_weight":
        class_weight = dict(zip([x for x in classes], weight_list))
        return class_weight
    elif weight_type == "sample_weight":
        class_weight = dict(zip([x for x in classes], weight_list))
        sample_weight = class_weight_to_sample_weight(labels_list, class_weight)
        return sample_weight
    else:
        return weight_list


def create_class_sample_weight_custom(labels_list, balanced="balanced", weight_type="class_weight"):
    
    count_class = count_class_samples_nums(labels_list)
    n_samples = np.sum(list(count_class.values()))
    classes = count_class.keys()
    n_classes = len(classes)
    class_weight = dict()
    weight = sum(class_weight.values())
    
    for cls in classes:
        cls_num = float(count_class[cls])
        if balanced == "log_balanced":
            mu = 0.15
            score = math.log(mu * n_samples / cls_num)
            class_weight[cls] = score if score > 1.0 else 1.0
        elif balanced == "balanced":
            # score = n_samples / (n_classes * np.bincount(lt_steps))
            score = n_samples / (n_classes * cls_num)
            class_weight[cls] = score
        elif balanced == "auto":
            # N / float(count[i])
            score = n_samples / cls_num
            class_weight[cls] = score
        else:
            raise Exception("Error:{}".format(balanced))
    # loss_weight = {k: v / weight for k, v in class_weight.items()}
    if weight_type == "class_weight":
        return class_weight
    elif weight_type == "sample_weight":
        sample_weight = class_weight_to_sample_weight(labels_list, class_weight)
        return sample_weight
    else:
        raise Exception("Error:{}".format(weight_type))


def create_sample_weight_torch(labels_list, nclasses=None):
    '''
    Make a vector of weights for each image in the dataset, based
    on class frequency. The returned vector of weights can be used
    to create a WeightedRandomSampler for a DataLoader to have
    class balancing when sampling for a training batch.
        images - torchvisionDataset.imgs
        nclasses - len(torchvisionDataset.classes)
    https://discuss.pytorch.org/t/balanced-sampling-between-classes-with-torchvision-dataloader/2703/3
    labels_list = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4]
    weight       =[3.6, 3.6, 3.6, 3.6, 3.6, 3.6, 3.6, 3.6, 3.6, 3.6, 9.0, 9.0, 9.0, 9.0, 4.5, 4.5, 4.5, 4.5]
    '''
    if not nclasses:
        nclasses = len(set(labels_list))
    classes_dict = count_class_samples_nums(labels_list)
    count = list(classes_dict.values())
    weight_per_class = [0.] * nclasses
    N = float(sum(count))  # total number of images
    for i in range(nclasses):
        weight_per_class[i] = N / float(count[i])
    weight = [0] * len(labels_list)
    for idx, name in enumerate(labels_list):
        weight[idx] = weight_per_class[name]

    return weight


def keras_example(class_weight, sample_weight):
   
    import tensorflow as tf
    train_dataset = ...
    steps_per_epoch = ...
    model = tf.keras.models.Sequential([
        tf.keras.layers.Dense(512, activation=None, name="fc1")
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.fit(train_dataset,
              steps_per_epoch=steps_per_epoch,
              sample_weight=sample_weight,
              class_weight='auto')


if __name__ == "__main__":
    # random labels_dict
    # labels_dict = {0: 2813, 1: 78, 2: 2814, 3: 78, 4: 7914, 5: 248, 6: 7914, 7: 248}
    labels_list = [4, 1, 2, 3, 2, 3, 3, 4, 4, 4, 0]
    print("create_class_sample_weight_custom-------------------------")
    w1 = create_class_sample_weight_custom(labels_list, balanced="balanced", weight_type="class_weight")
    w2 = create_class_sample_weight_custom(labels_list, balanced="balanced", weight_type="sample_weight")
    print("class_weight :{}".format(w1))
    print("labels_list  :{}".format(labels_list))
    print("sample_weight:{}".format(w2))
    print("create_class_sample_weight_sklearn-------------------------")
    w2 = create_class_sample_weight_sklearn(labels_list, balanced="balanced", weight_type="class_weight")
    w3 = create_class_sample_weight_sklearn(labels_list, balanced="balanced", weight_type="sample_weight")
    print("class_weight :{}".format(w2))
    print("labels_list  :{}".format(labels_list))
    print("sample_weight:{}".format(w3))
    # print(class_weight_to_sample_weight(labels_list, w2))
    # w3 = create_sample_weight_torch(labels_list, nclasses=5)
    # print(w3)
