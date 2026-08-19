% =========================================================
% SMART GROUP ATTENDANCE SYSTEM
% ResNet-18 Transfer Learning
% FINAL FIXED VERSION
% =========================================================

clc;
clear;
close all;

%% ========================================================
% PATHS
% =========================================================

dataset_path   = "D:\dNi\dataAugmentation";
graph_path     = 'D:\dNi\graphsmat';
model_savepath = 'D:\dNi\scripts\resnet18_model.mat';

if ~exist(graph_path, 'dir')
    mkdir(graph_path);
end

%% ========================================================
% SETTINGS
% =========================================================

image_size = [224 224 3];

%% ========================================================
% LOAD DATASET
% =========================================================

fprintf('========================================\n');
fprintf('Loading dataset...\n');
fprintf('========================================\n');

imds = imageDatastore(dataset_path, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Automatically count students/classes
students = categories(imds.Labels);
num_classes = numel(students);

fprintf('Total Students : %d\n', num_classes);
fprintf('Total Images   : %d\n', numel(imds.Files));

% Display images per student
tbl = countEachLabel(imds);
disp(tbl);

%% ========================================================
% TRAIN / TEST SPLIT
% =========================================================

[imds_train, imds_test] = splitEachLabel(imds, ...
    0.8, ...
    'randomized');

fprintf('\nTraining Images : %d\n', numel(imds_train.Files));
fprintf('Testing Images  : %d\n', numel(imds_test.Files));

%% ========================================================
% DATA AUGMENTATION
% =========================================================

fprintf('\nCreating augmented dataset...\n');

augmenter = imageDataAugmenter( ...
    'RandRotation', [-20 20], ...
    'RandXTranslation', [-15 15], ...
    'RandYTranslation', [-15 15], ...
    'RandXScale', [0.9 1.1], ...
    'RandYScale', [0.9 1.1], ...
    'RandXReflection', true);

aug_train = augmentedImageDatastore( ...
    image_size, ...
    imds_train, ...
    'DataAugmentation', augmenter, ...
    'ColorPreprocessing', 'gray2rgb');

aug_test = augmentedImageDatastore( ...
    image_size, ...
    imds_test, ...
    'ColorPreprocessing', 'gray2rgb');

%% ========================================================
% LOAD PRETRAINED RESNET-18
% =========================================================

fprintf('\nLoading pretrained ResNet-18...\n');

net = resnet18;

lgraph = layerGraph(net);

%% ========================================================
% MODIFY FINAL LAYERS
% =========================================================

fprintf('Replacing final layers...\n');

new_fc = fullyConnectedLayer(num_classes, ...
    'Name', 'new_fc', ...
    'WeightLearnRateFactor', 20, ...
    'BiasLearnRateFactor', 20);

new_class = classificationLayer('Name', 'new_classoutput');

% Replace layers
lgraph = replaceLayer(lgraph, 'fc1000', new_fc);

lgraph = replaceLayer(lgraph, ...
    'ClassificationLayer_predictions', ...
    new_class);

fprintf('Final layers replaced successfully\n');

%% ========================================================
% TRAINING OPTIONS
% =========================================================

fprintf('\nConfiguring training options...\n');

options = trainingOptions('adam', ...
    'MiniBatchSize', 16, ...
    'MaxEpochs', 35, ...
    'InitialLearnRate', 3e-4, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.2, ...
    'LearnRateDropPeriod', 8, ...
    'L2Regularization', 1e-4, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', aug_test, ...
    'ValidationFrequency', 5, ...
    'Verbose', true, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'auto');

%% ========================================================
% TRAIN NETWORK
% =========================================================

fprintf('\n========================================\n');
fprintf('STARTING TRAINING...\n');
fprintf('========================================\n');

tic;

trained_net = trainNetwork( ...
    aug_train, ...
    lgraph, ...
    options);

train_time = toc;

fprintf('\nTraining completed!\n');
fprintf('Training Time : %.2f minutes\n', train_time/60);

%% ========================================================
% EVALUATE MODEL
% =========================================================

fprintf('\n========================================\n');
fprintf('EVALUATING MODEL...\n');
fprintf('========================================\n');

Y_pred = classify(trained_net, aug_test);

Y_test = imds_test.Labels;

accuracy = mean(Y_pred == Y_test) * 100;

fprintf('\n✅ FINAL TEST ACCURACY : %.2f%%\n', accuracy);

%% ========================================================
% PER-STUDENT ACCURACY
% =========================================================

students = unique(Y_test);

fprintf('\n========================================\n');
fprintf('PER-STUDENT ACCURACY\n');
fprintf('========================================\n');

fprintf('%-25s %s\n', 'Student', 'Accuracy');
fprintf('%s\n', repmat('-',1,45));

per_acc = zeros(length(students),1);

for i = 1:length(students)

    idx = Y_test == students(i);

    correct = sum(Y_pred(idx) == Y_test(idx));

    total = sum(idx);

    acc = (correct / total) * 100;

    per_acc(i) = acc;

    if acc >= 80
        flag = '✅';
    else
        flag = '⚠️ ';
    end

    fprintf('%s %-23s → %.1f%% (%d/%d)\n', ...
        flag, ...
        char(students(i)), ...
        acc, ...
        correct, ...
        total);
end

%% ========================================================
% CONFUSION MATRIX
% =========================================================

fprintf('\nGenerating confusion matrix...\n');

figure( ...
    'Name', 'Confusion Matrix', ...
    'Position', [100 100 1200 900]);

cm = confusionchart(Y_test, Y_pred, ...
    'Title', 'ResNet-18 Confusion Matrix', ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');

cm.FontSize = 8;

saveas(gcf, fullfile(graph_path, ...
    'resnet18_confusion_matrix.png'));

fprintf('Confusion matrix saved\n');

%% ========================================================
% PER-STUDENT ACCURACY GRAPH
% =========================================================

fprintf('Generating accuracy graph...\n');

figure( ...
    'Name', 'Per Student Accuracy', ...
    'Position', [100 100 1500 600]);

% Create colors
colors = zeros(length(students),3);

for i = 1:length(students)

    if per_acc(i) >= 90

        colors(i,:) = [0.18 0.80 0.44];

    elseif per_acc(i) >= 70

        colors(i,:) = [0.95 0.61 0.07];

    else

        colors(i,:) = [0.91 0.30 0.24];

    end
end

% Create bar graph
b = bar(per_acc, 'FaceColor', 'flat');

% FIXED ERROR
b.CData = colors;

xticks(1:length(students));

xticklabels(cellstr(students));

xtickangle(45);

ylabel('Accuracy (%)');

title( ...
    'Per Student Accuracy - ResNet18', ...
    'FontSize', 14, ...
    'FontWeight', 'bold');

ylim([0 110]);

grid on;

% Reference lines
yline(90, '--', '90%', ...
    'Color', 'green', ...
    'LineWidth', 1.5);

yline(70, '--', '70%', ...
    'Color', [0.85 0.33 0.10], ...
    'LineWidth', 1.5);

% Add labels above bars
for i = 1:length(students)

    text( ...
        i, ...
        per_acc(i)+1.5, ...
        sprintf('%.0f%%', per_acc(i)), ...
        'HorizontalAlignment', 'center', ...
        'FontSize', 7);
end

set(gcf, ...
    'Units', 'normalized', ...
    'OuterPosition', [0 0 1 1]);

saveas(gcf, fullfile(graph_path, ...
    'resnet18_accuracy_bar.png'));

fprintf('Accuracy graph saved\n');

%% ========================================================
% SAVE MODEL
% =========================================================

fprintf('\nSaving model...\n');

save(model_savepath, ...
    'trained_net', ...
    '-v7.3');

fprintf('Model saved successfully\n');

%% ========================================================
% FINAL SUMMARY
% =========================================================

fprintf('\n');
fprintf('========================================\n');
fprintf('FINAL RESULTS SUMMARY\n');
fprintf('========================================\n');

fprintf('Model              : ResNet-18\n');
fprintf('Students           : %d\n', num_classes);

fprintf('Training Images    : %d\n', ...
    numel(imds_train.Files));

fprintf('Testing Images     : %d\n', ...
    numel(imds_test.Files));

fprintf('Final Accuracy     : %.2f%%\n', accuracy);

fprintf('Training Time      : %.2f Minutes\n', ...
    train_time/60);

fprintf('========================================\n');

if accuracy >= 95

    fprintf('EXCELLENT MODEL PERFORMANCE\n');

elseif accuracy >= 90

    fprintf('VERY GOOD MODEL PERFORMANCE\n');

elseif accuracy >= 80

    fprintf('GOOD MODEL PERFORMANCE\n');

else

    fprintf('MODEL NEEDS IMPROVEMENT\n');

end

fprintf('========================================\n');