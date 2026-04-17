import React from 'react';
import ReactECharts from 'echarts-for-react';
import PropTypes from 'prop-types';

const ConfusionMatrix = ({ labels, confusionMatrix, onCellClick, selectedCell }) => {
  if (!labels || !confusionMatrix || labels.length === 0) {
    return (
      <div className="empty-state">
        <p>No data available</p>
      </div>
    );
  }

  const getOption = () => {
    const data = [];
    for (let i = 0; i < labels.length; i++) {
      for (let j = 0; j < labels.length; j++) {
        data.push([j, i, confusionMatrix[i][j]]);
      }
    }

    const isSelected = (params) => {
      if (!selectedCell) return false;
      return params.data[0] === selectedCell.pred && params.data[1] === selectedCell.true;
    };

    return {
      tooltip: {
        position: 'top',
        formatter: (params) => {
          return `
            <div style="padding: 8px;">
              <div><strong>True Label:</strong> ${labels[params.data[1]]}</div>
              <div><strong>Predicted Label:</strong> ${labels[params.data[0]]}</div>
              <div><strong>Count:</strong> ${params.data[2]}</div>
              ${params.data[1] === params.data[0] ? 
                '<div style="color: #52c41a; margin-top: 4px;"><strong>✓ Correct Prediction</strong></div>' : 
                '<div style="color: #ff4d4f; margin-top: 4px;"><strong>✗ Misclassification</strong></div>'}
            </div>
          `;
        }
      },
      grid: {
        left: '15%',
        right: '10%',
        top: '10%',
        bottom: '20%'
      },
      xAxis: {
        type: 'category',
        data: labels,
        splitArea: {
          show: true
        },
        axisLabel: {
          rotate: 30,
          fontSize: 11
        },
        name: 'Predicted Label',
        nameLocation: 'middle',
        nameGap: 50,
        nameTextStyle: {
          fontSize: 13,
          fontWeight: 600
        }
      },
      yAxis: {
        type: 'category',
        data: labels,
        splitArea: {
          show: true
        },
        axisLabel: {
          fontSize: 11
        },
        name: 'True Label',
        nameLocation: 'middle',
        nameGap: 70,
        nameTextStyle: {
          fontSize: 13,
          fontWeight: 600
        }
      },
      visualMap: {
        min: 0,
        max: Math.max(...confusionMatrix.flat()),
        calculable: true,
        orient: 'horizontal',
        left: 'center',
        bottom: '5%',
        inRange: {
          color: ['#e0f7fa', '#4dd0e1', '#0097a7', '#006064']
        }
      },
      series: [
        {
          name: 'Confusion Matrix',
          type: 'heatmap',
          data: data,
          label: {
            show: true,
            fontSize: 11,
            fontWeight: 600,
            color: '#333'
          },
          emphasis: {
            itemStyle: {
              shadowBlur: 10,
              shadowColor: 'rgba(0, 0, 0, 0.3)'
            }
          },
          itemStyle: {
            borderRadius: 2
          }
        }
      ]
    };
  };

  const handleChartClick = (params) => {
    if (onCellClick && params.componentType === 'series') {
      const trueIdx = params.data[1];
      const predIdx = params.data[0];
      const count = params.data[2];
      
      onCellClick({
        true: trueIdx,
        trueLabel: labels[trueIdx],
        pred: predIdx,
        predLabel: labels[predIdx],
        count: count,
        isCorrect: trueIdx === predIdx
      });
    }
  };

  const onEvents = {
    click: handleChartClick
  };

  return (
    <div className="matrix-container">
      <ReactECharts
        option={getOption()}
        style={{ height: '100%', width: '100%' }}
        onEvents={onEvents}
        opts={{ renderer: 'canvas' }}
      />
    </div>
  );
};

ConfusionMatrix.propTypes = {
  labels: PropTypes.arrayOf(PropTypes.string),
  confusionMatrix: PropTypes.arrayOf(PropTypes.arrayOf(PropTypes.number)),
  onCellClick: PropTypes.func,
  selectedCell: PropTypes.shape({
    true: PropTypes.number,
    pred: PropTypes.number
  })
};

export default ConfusionMatrix;
