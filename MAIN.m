  BiGRU：
  p_train = cell(M,1);
    for i = 1:M
        p_train{i,1} = P_train(:,i);
    end

    p_test = cell(N,1);
    for i = 1:N
        p_test{i,1} = P_test(:,i);
    end

    layers_forward = [ ...
    sequenceInputLayer(kim)
    gruLayer(10, 'OutputMode', 'last')
    reluLayer
    fullyConnectedLayer(1)
    regressionLayer
];

layers_backward = [ ...
    sequenceInputLayer(kim)
    gruLayer(10, 'OutputMode', 'last')
    reluLayer
    fullyConnectedLayer(1)
    regressionLayer
];
options = trainingOptions('adam', ...
    'MaxEpochs', 1200, ...
    'InitialLearnRate', 5e-3, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.1, ...
    'LearnRateDropPeriod', 800, ...
    'Shuffle', 'every-epoch', ...
    'Verbose', false, ...         
    'Plots', 'none');                



BiLSTM:
    p_train = cell(M,1);
    for i = 1:M
        p_train{i,1} = P_train(:,i);
    end

    p_test = cell(N,1);
    for i = 1:N
        p_test{i,1} = P_test(:,i);
    end


    layers = [ ...
        sequenceInputLayer(kim)
        bilstmLayer(10, 'OutputMode', 'last')
        reluLayer
        fullyConnectedLayer(1)
        regressionLayer];

   
    options = trainingOptions('adam', ...
        'MaxEpochs', 1200, ...
        'InitialLearnRate', 5e-3, ...
        'LearnRateSchedule', 'piecewise', ...
        'LearnRateDropFactor', 0.1, ...
        'LearnRateDropPeriod', 800, ...
        'Shuffle', 'every-epoch', ...
        'Verbose', false);
